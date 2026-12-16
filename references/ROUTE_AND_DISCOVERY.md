# Route Selection and PhysicsNeMo Model Discovery

## Route selection

`plan_training` requires an explicit `route` parameter (A/B/C/D/E/F) after the
G1 verdict. Use `route="auto"` only when the user asks for data-driven
recommendation. Route selection is driven by data type and physics, not by a
fixed priority order. Any route can be the correct primary recommendation
depending on the data.

## PhysicsNeMo model discovery (Route D)

When Route D is recommended, prefer delegating model/example/datapipe discovery
to the `physicsnemo-discover` skill. It live-verifies class names and paths
against the user's installed PhysicsNeMo version - static references go stale.
Periodically sync the `physicsnemo-discover` skill from
`github.com/NVIDIA/physicsnemo/skills/` to pick up new examples and model
families. If the skill is not available, fall back to
`references/PHYSICSNEMO_EXAMPLES.md` plus live Glob/Grep, and flag the result
as unverified.
