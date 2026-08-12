# Security Policy

## Supported Versions

Security fixes target the current default branch. Historical checkpoints and
unreleased local artifacts are not supported releases.

## Reporting A Vulnerability

Do not disclose a suspected vulnerability in a public issue. Contact the
repository owner privately through the security-reporting channel configured
on the GitHub repository. Include reproduction steps, affected files or
versions, impact, and any proposed mitigation.

Until a private contact channel is configured, do not publish exploit details;
open a minimal issue asking the maintainer to establish private contact.

## Checkpoint Safety

PyTorch `.pt` files may contain Pickle data and must be treated as executable
content. Only load checkpoints from trusted sources and verify published
SHA-256 hashes first. A future public weight release should use Safetensors as
its primary format.
