#pragma once

// A one-connection-at-a-time HTTP/1.1 server on 127.0.0.1, for driving
// LLMClient through its real curl code without reaching any provider.
//
// Each test queues the replies it wants, in order; the server records every
// request it receives (path, headers, body) so the test can check what the
// client sent. A reply can be delayed, sent in chunks with pauses between them
// (a stream), or withheld entirely (a server that accepts and never answers).
//
// POSIX sockets only: the Windows build leaves the tests that use it out.

#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cctype>
#include <chrono>
#include <deque>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

namespace fake_http {

struct Reply {
    int status = 200;
    /// Written one after another; the connection closes after the last one,
    /// which is what ends the body (no Content-Length is sent).
    std::vector<std::string> chunks;
    int delay_before_ms = 0;    // before the status line
    int delay_between_ms = 0;   // between two chunks

    static Reply json(const nlohmann::json& body, int status = 200) {
        Reply r;
        r.status = status;
        r.chunks = {body.dump()};
        return r;
    }
    static Reply text(const std::string& body, int status = 200) {
        Reply r;
        r.status = status;
        r.chunks = {body};
        return r;
    }
    /// One chunk per line, each followed by "\n", sent `gap_ms` apart.
    static Reply lines(const std::vector<std::string>& ls, int gap_ms = 0) {
        Reply r;
        for (const auto& l : ls) r.chunks.push_back(l + "\n");
        r.delay_between_ms = gap_ms;
        return r;
    }
};

struct Request {
    std::string method;
    std::string path;                            // with the query string
    std::map<std::string, std::string> headers;  // lower-cased names
    std::string body;

    nlohmann::json json() const { return nlohmann::json::parse(body); }
    std::string header(const std::string& lower_name) const {
        auto it = headers.find(lower_name);
        return it == headers.end() ? "" : it->second;
    }
};

class Server {
public:
    Server() {
        fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
        if (fd_ < 0) throw std::runtime_error("fake_http: socket() failed");
        int one = 1;
        ::setsockopt(fd_, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
        addr.sin_port = 0;  // any free port
        if (::bind(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
            ::listen(fd_, 8) != 0) {
            ::close(fd_);
            throw std::runtime_error("fake_http: bind/listen failed");
        }
        socklen_t len = sizeof(addr);
        ::getsockname(fd_, reinterpret_cast<sockaddr*>(&addr), &len);
        port_ = ntohs(addr.sin_port);
        thread_ = std::thread([this] { run(); });
    }

    ~Server() {
        stop_ = true;
        if (thread_.joinable()) thread_.join();
        ::close(fd_);
    }

    Server(const Server&) = delete;
    Server& operator=(const Server&) = delete;

    /// Base URL, no path: what LLMConfig::endpoint takes.
    std::string url() const { return "http://127.0.0.1:" + std::to_string(port_); }

    /// Queue the reply for the next request. With nothing queued the server
    /// answers 500.
    void reply(Reply r) {
        std::lock_guard lock(m_);
        replies_.push_back(std::move(r));
    }

    std::vector<Request> requests() const {
        std::lock_guard lock(m_);
        return requests_;
    }

    /// The only request received; throws when there were none or several.
    Request only() const {
        auto rs = requests();
        if (rs.size() != 1)
            throw std::runtime_error("fake_http: expected 1 request, got " +
                                     std::to_string(rs.size()));
        return rs[0];
    }

private:
    void run() {
        while (!stop_) {
            pollfd p{fd_, POLLIN, 0};
            if (::poll(&p, 1, 50) <= 0) continue;
            int c = ::accept(fd_, nullptr, nullptr);
            if (c < 0) continue;
#ifdef SO_NOSIGPIPE
            int one = 1;
            ::setsockopt(c, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof(one));
#endif
            serve(c);
            ::close(c);
        }
    }

    // Sleeps in small steps so a server being torn down never holds a test up.
    void pause(int ms) {
        auto end = std::chrono::steady_clock::now() + std::chrono::milliseconds(ms);
        while (!stop_ && std::chrono::steady_clock::now() < end)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    bool sendAll(int c, const std::string& s) {
        size_t off = 0;
        while (off < s.size()) {
#ifdef MSG_NOSIGNAL
            ssize_t n = ::send(c, s.data() + off, s.size() - off, MSG_NOSIGNAL);
#else
            ssize_t n = ::send(c, s.data() + off, s.size() - off, 0);
#endif
            if (n <= 0) return false;
            off += static_cast<size_t>(n);
        }
        return true;
    }

    // Reads until `pred(buf)` holds; false if the peer closed or 5 s passed.
    template <typename Pred>
    bool readUntil(int c, std::string& buf, Pred pred) {
        auto end = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        char tmp[4096];
        while (!pred(buf)) {
            if (stop_ || std::chrono::steady_clock::now() > end) return false;
            pollfd p{c, POLLIN, 0};
            if (::poll(&p, 1, 50) <= 0) continue;
            ssize_t n = ::recv(c, tmp, sizeof(tmp), 0);
            if (n <= 0) return false;
            buf.append(tmp, static_cast<size_t>(n));
        }
        return true;
    }

    void serve(int c) {
        std::string buf;
        if (!readUntil(c, buf, [](const std::string& b) {
                return b.find("\r\n\r\n") != std::string::npos;
            }))
            return;

        Request req;
        const size_t head_end = buf.find("\r\n\r\n");
        std::string head = buf.substr(0, head_end);
        std::string rest = buf.substr(head_end + 4);

        size_t line_end = head.find("\r\n");
        std::string first = head.substr(0, line_end);
        size_t sp1 = first.find(' ');
        size_t sp2 = first.find(' ', sp1 + 1);
        req.method = first.substr(0, sp1);
        req.path = first.substr(sp1 + 1, sp2 - sp1 - 1);

        size_t pos = line_end == std::string::npos ? head.size() : line_end + 2;
        while (pos < head.size()) {
            size_t e = head.find("\r\n", pos);
            if (e == std::string::npos) e = head.size();
            std::string h = head.substr(pos, e - pos);
            size_t colon = h.find(':');
            if (colon != std::string::npos) {
                std::string name = h.substr(0, colon);
                for (auto& ch : name) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
                std::string value = h.substr(colon + 1);
                while (!value.empty() && value.front() == ' ') value.erase(0, 1);
                req.headers[name] = value;
            }
            pos = e + 2;
        }

        if (req.header("expect") == "100-continue") {
            sendAll(c, "HTTP/1.1 100 Continue\r\n\r\n");
        }
        size_t want = 0;
        if (auto cl = req.header("content-length"); !cl.empty()) want = std::stoul(cl);
        if (!readUntil(c, rest, [want](const std::string& b) { return b.size() >= want; }))
            return;
        req.body = rest.substr(0, want);

        Reply r;
        bool have = false;
        {
            std::lock_guard lock(m_);
            requests_.push_back(req);
            if (!replies_.empty()) {
                r = std::move(replies_.front());
                replies_.pop_front();
                have = true;
            }
        }
        if (!have) r = Reply::text("no reply queued", 500);

        pause(r.delay_before_ms);
        if (stop_) return;
        std::string status = "HTTP/1.1 " + std::to_string(r.status) +
                             (r.status == 200 ? " OK" : " Error") + "\r\n" +
                             "Content-Type: application/json\r\n"
                             "Connection: close\r\n\r\n";
        if (!sendAll(c, status)) return;
        for (size_t i = 0; i < r.chunks.size(); ++i) {
            if (i > 0) pause(r.delay_between_ms);
            if (stop_ || !sendAll(c, r.chunks[i])) return;
        }
    }

    int fd_ = -1;
    int port_ = 0;
    std::atomic<bool> stop_{false};
    std::thread thread_;
    mutable std::mutex m_;
    std::deque<Reply> replies_;
    std::vector<Request> requests_;
};

}  // namespace fake_http
