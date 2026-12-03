# Nidra — design concept (own identity; NOT the navy/white look of earlier projects)

**Metaphor:** "The night, measured." A real, natural night sky over a calm sea horizon at dusk-to-dawn; the 8-hour ECG night is a slow sunrise arc. Breathing events appear as the sea's swell flattening (an apnea) — one honest, physical metaphor, not a cartoon.

**Palette (bright, vivid, not white-dominant):**
- Dusk teal-green #0FB5A6 (healthy breathing)
- Coral-vermilion #FF5A4D (apnea / alert)
- Saffron #FFB627 (uncertain / abstain)
- Deep lagoon #0A3D4A background gradient into warm amber horizon #FF9A4D
- Ink #0B1F26 text on light glass cards; glass surfaces rgba(255,255,255,0.16) with blur

**Type:** Fraunces (display, humane serif) + Space Grotesk (UI) + JetBrains Mono (numbers, clinical units). Self-hosted.

**Spacing:** 4-pt scale (4/8/12/16/24/40/64).

**Motion language:** slow, tidal easing (cubic-bezier(.22,.61,.36,1)); one hero moment — the camera glides from stars down to the sea while the ECG trace draws itself across the water; scroll-linked chapters.

**Signature element:** 3D sea surface (Three.js, shader-based, physically plausible swell) whose amplitude is driven by the model's breathing probability for the selected recording; real ECG strip floating above it.

**3D rules (from user preferences):** overlays/cards stay small and never cover the scene; realistic natural scenery; no point-cloud blobs; well-formed geometry; static image fallback if WebGL fails; prefers-reduced-motion honoured; contrast >= 4.5:1; core flow (pick a recording -> see timeline vs expert labels -> AHI estimate vs reference) clear within 5 s.

**Honesty UI:** a permanent "Not a diagnosis" chip; every number shows its CI; a "Leaky split vs Honest split" bar-pair as the second hero moment; failure cases shown, not hidden.
