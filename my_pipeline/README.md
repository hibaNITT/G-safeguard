# Existing MAS pipeline integration

This directory is reserved for a defensive adapter between the existing `recon → hypothesis → exec → verify` workflow and the G-Safeguard monitor.

No adapter code is written yet. Before designing one, inspect the existing pipeline's actual agent boundaries, message/state format, and execution controls. Keep the work focused on defensive monitoring and controlled tests; do not run model-generated code outside a sandbox/container.
