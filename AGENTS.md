# Contest verification

For continuity, start with the [20 December 2026 handoff](docs/handoff.md). It records the last submission, known failures, saved evidence and unfinished harness work.

Preserve the team's limited submission attempts. Test locally before submitting.

- Use GPT Astra through the metered controller for generation. Never use local GPU models. The Mac Docker checks run independently of GPU7.
- For the usage window ending 22 December 2026 at 09:26 IST, the user approved a 24% cutoff and a single further five percentage points only if that cutoff is reached. Check the persisted meter first. The extra five points have already been applied if the cutoff shows 29%. At 29%, stop and ask the user before more model requests. Do not reset the meter or carry the extension into a later window.
- On this Mac, run `sh mac-docker.sh path/to/submission.zip` on the exact candidate. Use the current round data for pre-submission checks. The [README](README.md) explains the Docker setup and reports.
- Check the archive SHA-256, container limits, public cases, Crew and Vehicle Routing stress cases and prior portal failures. Stop on a failed or incomplete check. Never upload a different ZIP from the one tested.
- GPU7 comparisons and offline unit tests are useful for development. They cannot substitute for the Docker checks. Private cases remain unknown.
- Follow the [review checklist](docs/main-track.md#human-review-before-any-upload). Keep solver changes in the generation workflow. A request to test or prepare an archive does not authorize an upload.
