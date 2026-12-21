# Security policy

## Supported versions

Only the latest release receives security updates.

## Reporting a vulnerability

Please report vulnerabilities privately through GitHub: open the **Security** tab of this
repository and choose **Report a vulnerability**. Do not open a public issue.

You can expect an acknowledgement within 7 days. Confirmed issues are fixed in a new release and
credited to the reporter unless anonymity is requested.

## Scope and safe use

This repository contains research code that trains models on public intrusion-detection
datasets. It only loads models and files that it produces itself. Do not load third-party Keras
models or archives with this environment.

Dependencies are pinned in `requirements.txt` and checked automatically:
- pip-audit and Dependabot for known vulnerabilities in dependencies;
- CodeQL and Bandit for issues in the code.
