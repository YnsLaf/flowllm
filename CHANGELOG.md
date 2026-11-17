# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project follows [Semantic Versioning](https://semver.org/).

## [0.1.0] - Unreleased

### Added

- MLX streaming, expert caching, tuning, GGUF streaming, and Qwen-Image streaming from the merged work through PR #26.
- A curated offline model registry, `flowllm models`, and `flowllm doctor` diagnostics.
- Packaging extras for MLX, llama.cpp, benchmarks, macOS, and development.

### Changed

- Prepared the first public release as version 0.1.0.
- Moved matplotlib to the optional benchmark extra.

### Fixed

- Removed committed macOS Finder metadata and made the package wheel include its model registry.
