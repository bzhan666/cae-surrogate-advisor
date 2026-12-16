# References Loading Guide

Read references on demand, not all at once. The table below maps user intent
to the minimum set of references to load.

| User question | Read | Expected output |
|---|---|---|
| "Can I build a surrogate from this data?" | G0_DATA_AUDIT.md | Data audit report + feasibility verdict |
| "Is this data linear?" | G1_LINEARITY_ROM.md | G1 gate verdict + error numbers |
| "Which algorithm should I use?" | G2_ROUTE_SELECTION.md | Route recommendation + primary library |
| "Why this route / how should Route D use model discovery?" | ROUTE_AND_DISCOVERY.md | Data-driven route policy + discovery/fallback rules |
| "How do I implement POD + regression?" | G2_POD_SURROGATE.md | EZyRB recipe + tutorial links |
| "Which neural operator for geometry-varying data?" | G3_NEURAL_ARCHITECTURE.md | PhysicsNeMo pairing + MGN/BSMS/Transolver menu |
| "physicsnemo-discover skill is unavailable" | PHYSICSNEMO_EXAMPLES.md + G3_NEURAL_ARCHITECTURE.md | Static index fallback, explicitly flagged unverified |
| "What accuracy should I expect?" | G4_TRAINING_DISCIPLINE.md | Acceptance checklist + metric definitions |
| "Show me prior case studies" | CASE_STUDY_BOOM.md or CASE_STUDIES_EXTENDED.md | Benchmark numbers + lessons learned |
| "How do I use EZyRB / pyMOR / PyDMD?" | TUTORIALS_CLASSICAL.md | Tutorial links + API sketches |
