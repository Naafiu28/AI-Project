# Security Policy

## Supported Versions

Only the latest release line receives bug and security fixes.

| Version | Supported |
| ------- | --------- |
| 3.0.x   | Yes       |
| < 3.0   | No        |

## Reporting a Vulnerability

Please **do not** open a public issue for security vulnerabilities.

Instead, report vulnerabilities responsibly through one of the following channels:

1. **GitHub Private Vulnerability Reporting:** Use the **Security → Advisories → Report a vulnerability** button on this repository (if enabled).
2. **Email:** Contact the maintainer at `naafiu28@gmail.com` with `[SECURITY]` in the subject line.

Please include:
- A clear description of the issue and potential impact
- Steps to reproduce or a minimal proof of concept
- Affected file(s), version, and Python environment details

You can expect an initial acknowledgement within **72 hours** and a status update once the issue has been triaged.

## Security Notes

- **Model Loading:** Pre-trained `.joblib` pipelines use Python serialization (`pickle`). Only load model files from trusted sources (such as official GitHub Releases for this repository).
- **Local Privacy:** Text entered in the desktop GUI (`cyberbullying_detection.py`) or CLI (`cli.py`) is processed locally and never sent to external servers.
