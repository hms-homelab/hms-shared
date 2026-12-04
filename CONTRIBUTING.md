# Contributing to hms-shared

hms-shared is the C++ library the HMS services share: configuration, time utilities, the database pool and queries, the MQTT client and the LLM client. Services such as [hms-cpap](https://github.com/hms-homelab/hms-cpap) pin a release tag of it, so a change here reaches them only when they move to the new tag.

## The rules

1. **Work in a fork.** Only maintainers can create branches in this repository. Fork it, work on a branch of your fork, and open the pull request against `main`.
2. **Sign your commits.** `main` accepts signed commits only (GPG, SSH or S/MIME). See GitHub's guide to [signing commits](https://docs.github.com/authentication/managing-commit-signature-verification/signing-commits).
3. **One approving review.** A maintainer reviews and merges. Force pushes and branch deletion on `main` are blocked.
4. **Every check green.** A pull request from a fork runs CI once a maintainer approves the run. Required: `Build & Test (linux-amd64)` and `Build & Test (windows-x64)`.
5. **Coverage.** The rule is at least **80% of lines over the whole library**. The library is not there yet; the CI gate is turned on once it is. Until then a change must not lower it, and new code comes with its tests.
6. **Public API changes are versioned.** Adding to the API is a minor release (1.9.0 → 1.10.0); changing or removing it is a major one. Note it in `CHANGELOG.md` under the next version.
7. **No private data.** Never commit real data, serial numbers, names, IP addresses, passwords, tokens or API keys, in code, tests, fixtures or logs.

## Build and test on your machine

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Debug
cmake --build build -j
cd build && ctest --output-on-failure
```

The dependencies are in [`.github/workflows/ci.yml`](.github/workflows/ci.yml): apt packages for Linux, vcpkg for Windows. On macOS with Homebrew, add `-DOPENSSL_ROOT_DIR=$(brew --prefix openssl@3) -DCMAKE_PREFIX_PATH="$(brew --prefix)"` to the first command. hms-shared uses C++20 and Catch2 3.

**MQTT tests** talk to a real broker and skip without one. To run them, set `HMS_MQTT_TEST_BROKER` (host) and, if needed, `HMS_MQTT_TEST_PORT`, `HMS_MQTT_TEST_USER` and `HMS_MQTT_TEST_PASS`. A local Mosquitto works.

## Writing the change

- Follow the style of the code around it.
- A bug fix comes with a test that fails without the fix.

## Issues

- **Bugs and ideas:** [open an issue](https://github.com/hms-homelab/hms-shared/issues).
- **Security problems:** open an issue that says only that you found one, with no details. A maintainer will contact you.

## License

By contributing you agree that your contribution is licensed under the [MIT License](LICENSE).
