# Master UI/UX Design System — Nostalgic Engineering Sketch

**Applies to:** Every web app, interactive dashboard, Canvas/Page, demo video HUD, Matplotlib/scientific plot, benchmark chart, architecture diagram, and README visual built by Shiva Karri & Sylvie.

---

## 1. Design Philosophy: "Drafting Table Meets Live Telemetry"
Great engineering deserves an interface that looks like a classic technical notebook brought to life — warm, tactile, immediately legible, and unmistakably crafted.
- **Core engineering is the hero.** Never bury the real system (3D contact physics, force traces, CBF barriers, latency distributions, safety state transitions) behind flashy chrome, dark-mode neon gradients, or marketing fluff.
- **Nostalgic sketch, never messy.** Subtle hand-drafted energy (fine charcoal ink borders, offset hard shadows, drafting-grid paper texture, clean callout arrows and dimension brackets) paired with razor-sharp alignment, generous whitespace, and publication-grade data clarity.
- **5-second first impression rule.** Any professor, judge, or robotics engineer looking at a screenshot, app, or video frame for 5 seconds must immediately understand: *(1) what system this is, (2) what is happening right now, and (3) why the engineering is non-trivial.*

---

## 2. Color Palette (Warm Drafting Paper & Technical Inks)

| Role | Token | Hex | Usage |
|---|---|---|---|
| **Paper Canvas** | `--paper-bg` | `#F6F2E9` | Primary page/frame/figure background (warm vellum) |
| **Elevated Sheet** | `--paper-card` | `#FCF9F2` | Cards, HUD panels, chart plot area, modal sheets |
| **Drafting Grid** | `--paper-grid` | `#E6DFD0` | Subtle 16–24 px dot or crosshatch background grid |
| **Primary Ink** | `--ink-primary` | `#1C1B19` | Headings, primary borders (`1.5px–2px`), key traces, body text |
| **Secondary Ink** | `--ink-muted` | `#5C584F` | Axis labels, captions, metadata, secondary callouts |
| **Hairline Rule** | `--ink-rule` | `#CFC7B6` | Table dividers, minor gridlines, inactive tracks |
| **Cobalt Ink (Primary / Control)** | `--accent-cobalt` | `#24557A` | CBF boundaries, active controllers, primary CTAs, links |
| **Terracotta Ink (Force / Alert)** | `--accent-terracotta` | `#C4532F` | Peak force, violations, Tier-2 RASE stops, danger limits |
| **Sage Ink (Nominal / Safe)** | `--accent-sage` | `#2E6F52` | Nominal completion, safe margins, passing checks, recovery |
| **Ochre Ink (Caution / Tier-1)** | `--accent-ochre` | `#B57C1E` | Tier-1 recovery, slip warnings, uncertainty bands, highlights |

**Strict bans:**
- No default black/neon-cyan/magenta "gamer HUD" or generic SaaS purple-gradient templates.
- Never place raw saturated red (`#FF0000`) or raw bright green (`#00FF00`) on light paper or 3D renders.
- Dark 3D viewports (when needed for surgical/MuJoCo contrast) must sit inside crisp **drafting-paper frames** with charcoal ink borders (`1.5px–2px solid #1C1B19`) and warm vellum telemetry panels beside/below them.

---

## 3. Typography

- **Primary UI & Editorial Sans:** `"Anthropic Sans"`
  - **CSS / Web Stack:** `'Anthropic Sans', 'Instrument Sans', 'Plus Jakarta Sans', 'DM Sans', 'Inter', -apple-system, BlinkMacSystemFont, sans-serif`
  - **Linux / Python / Matplotlib / PIL Stack:** Check for `Anthropic Sans` first; fall back cleanly to `Instrument Sans` -> `Plus Jakarta Sans` -> `Inter` (all pre-installed on the box).
- **Technical Telemetry, Numbers & Code:** `'JetBrains Mono', 'IBM Plex Mono', monospace`
  - Always use **tabular numerals** (`font-variant-numeric: tabular-nums`) for live forces (`N`), timestamps (`s`), percentages, and latencies (`ms`) so numbers never jitter in videos or dashboards.
- **Sketch Callouts & Margin Notes (sparingly):** `'Architects Daughter', 'Patrick Hand', cursive` — used *only* for short blueprint-style diagram annotations (e.g., `"0 welds — pure friction"`, `"Tier-2 unload"`), never for body text, tables, or dense metrics.

**Type Scale & Contrast:**
- Crisp hierarchy: 1 clear title, 1–2 line subtitle/status, generous padding (`16–24 px` card insets).
- Minimum readable size: `13–14 px` in web UI; equivalent to `>= 11 pt` at 1280×720 in rendered demo MP4s and figures.
- Minimum contrast: `>= 7:1` for primary ink (`#1C1B19` on `#F6F2E9`/`#FCF9F2`), `>= 4.5:1` for muted ink.

---

## 4. Nostalgic Sketch Surface & Component Grammar

1. **Cards & Panels:**
   - Background: `--paper-card` (`#FCF9F2`), border: `1.5px solid #1C1B19`, subtle corner radius (`4px–8px`), optional crisp drafting offset shadow (`3px 3px 0px #1C1B19` or `#D8D0BF` for secondary cards — no blurry 30px drop shadows).
2. **Blueprint Callouts & Diagrams:**
   - Thin charcoal leader lines (`1.25px`) with small open circles or crisp arrowheads pointing directly at engineering features (jaw contact, vessel keep-out, active barrier, unload phase).
   - Corner registration marks or figure index badges (`FIG. 01`, `CAM-A · ENDOSCOPIC`, `CAM-B · 3/4 PROFILE`) in uppercase monospace (`0.08em` tracking).
3. **Charts, Plots & Live Demo HUDs (Matplotlib / PIL / Web):**
   - Warm vellum figure face (`#F6F2E9`) and axes face (`#FCF9F2`), top & right spines hidden, left & bottom spines `1.25px solid #1C1B19`.
   - Dashed light drafting gridlines (`#E6DFD0`), solid ink data curves (`2.0px`), translucent uncertainty bands (`alpha=0.18–0.22`), clear horizontal limit lines (`F_max`, `yield`) labeled directly on the plot rather than hiding meaning in a cramped legend.
   - Zero overlapping labels, zero clipped tick marks, zero cluttered multi-axis spaghetti.
4. **Status Pills & Badges:**
   - Outlined ink pills with light tinted paper fills:
     - Nominal / Pass: `#E6F1EB` fill, `#2E6F52` ink & border
     - Tier-1 Recovery / Warning: `#F8EED8` fill, `#B57C1E` ink & border
     - Tier-2 Safe Stop / Limit: `#F9E4DC` fill, `#C4532F` ink & border
     - CBF Active / Control: `#E3EEF5` fill, `#24557A` ink & border

---

## 5. Mandatory Council UI/UX Review Checklist
Every 7-bot council audit must verify:
1. **5-Second Clarity:** Does the main screen / demo frame / plot immediately highlight the core engineering claim?
2. **Design-System Adherence:** Warm drafting-paper palette, crisp ink-line hierarchy, Anthropic Sans / humanist sans + monospace tabular telemetry, zero generic dark-mode slop?
3. **Visual Legibility:** No clipped text, overlapping labels, microscopic fonts, or visually confusing 3D scenes (e.g., opaque blobs hiding the mechanism)?
4. **Honest Telemetry:** Do displayed numbers, units, and badges match live verified data with zero visual exaggeration?

---

## 6. Iconography & Nostalgic Line Glyphs (Zero Basic Emojis)
- **Never use basic OS/Unicode emojis** (e.g., 🚀, ✅, ⚠️, 📊, 🔥) inside any UI, dashboard, HUD, badge, chart, or README UI block.
- **Standard Icon Pack:** **Lucide Icons** (`lucide` / `lucide-react` / inline Lucide SVG paths) rendered in crisp `1.5px–1.75px` charcoal or accent ink strokes (`stroke-linecap="round"`, `stroke-linejoin="round"`, no glossy fills) so icons feel native to a technical drafting notebook.
- **Python / Matplotlib / PIL HUDs:** Render clean vector/SVG-derived Lucide-style geometric line glyphs (shield, activity waveform, crosshair, lock, alert triangle, play/pause, layers) in `--ink-primary` or accent inks — never fallback to bitmap OS emojis.
