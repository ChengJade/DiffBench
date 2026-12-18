# Security

DiffBench reads API credentials only from environment variables named in the provider configuration.
Never commit API keys, authorization headers, `.env` files, generated outputs, or checkpoint files.

Report suspected credential exposure privately to the repository maintainers. Revoke exposed keys
before opening an issue. Public bug reports must contain redacted logs only.
