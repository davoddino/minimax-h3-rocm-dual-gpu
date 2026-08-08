# Security

## Supported state

There is no supported public runtime release yet. The repository is a research
snapshot and its H3 public execution path is intentionally closed.

## Reporting

Do not include model-access tokens, authorization emails, private paths,
generated private media, IP addresses or machine credentials in a public
issue. Use the repository owner's private contact channel for a suspected
security problem until a dedicated reporting address is published.

## Operational rules

- Bind ComfyUI to `127.0.0.1` by default. Installed nodes execute code with the
  permissions of the ComfyUI process.
- Treat model files and workflows as untrusted input until verified.
- Use a dedicated user, private scratch directory and no-overwrite outputs.
- Never disable thermal protections. Resource supervision may fail a run
  closed, but must not modify unrelated processes.
- Inspect active GPU/KFD clients before an exclusive test. Do not terminate an
  unrelated workload to obtain an idle pair.
- Do not publish logs before scanning them for absolute paths and identifiers.
