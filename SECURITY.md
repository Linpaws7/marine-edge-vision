# Local operation

Use trusted files and a dedicated Python environment. The default demo needs no network. Installing packages requires a package index. The project contains no credentials, cloud client, pickle loader, external browser scripts or automatic model downloader. OpenVINO includes its own telemetry package. Its opt_in_out --opt_out command allows users to decline telemetry.

The optional HTTP server binds to 127.0.0.1 on port 8766. It exposes an explicit list of demo and report files and a read-only metrics endpoint. Anyone on the same machine may access it while running. Keep it off public networks and avoid reverse proxies. Close it with Ctrl+C. For offline review open the extracted index.html directly.

The SHA-256 list checks bundled models and sample inputs for accidental changes. An attacker who replaces both files and hashes could bypass it. Only use archives from a trusted source. Never run unfamiliar model files or decode untrusted media. Native video and model parsers have their own security risks. The input frame limits do not sandbox those libraries.

Store private recordings outside the repository. The runs directory is ignored by Git, but generated videos and CSVs remain on disk until deleted. Review staged files before publishing. Keep raw vessel imagery, crew identities, geographic information, local paths and private logs out of public commits. New benchmarks record the CPU model, operating system and runtime versions in reports.
