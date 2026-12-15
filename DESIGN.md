---
name: Eye check
description: A quick eye screening from one photo, read like an eye chart.
colors:
  ink: "#0d0d0d"
  ink-2: "#3a3a3a"
  ink-3: "#616161"
  ghost: "#8a8a8a"
  hair: "#e2e2e2"
  wash: "#f5f5f4"
  paper: "#ffffff"
  duo-red: "#b3261e"
  duo-green: "#1e7b34"
  amber: "#8f5400"
  blue: "#1f5fa8"
typography:
  display:
    fontFamily: "Hanken Grotesk, system-ui, sans-serif"
    fontSize: "clamp(44px, 5.4vw, 76px)"
    fontWeight: 800
    lineHeight: 1
    letterSpacing: "-0.035em"
  headline:
    fontFamily: "Hanken Grotesk, system-ui, sans-serif"
    fontSize: "30px"
    fontWeight: 650
    lineHeight: 1.2
    letterSpacing: "-0.015em"
  title:
    fontFamily: "Hanken Grotesk, system-ui, sans-serif"
    fontSize: "30px"
    fontWeight: 700
    lineHeight: 1.15
    letterSpacing: "-0.02em"
  body-large:
    fontFamily: "Hanken Grotesk, system-ui, sans-serif"
    fontSize: "19px"
    fontWeight: 400
    lineHeight: 1.45
  body:
    fontFamily: "Hanken Grotesk, system-ui, sans-serif"
    fontSize: "17px"
    fontWeight: 400
    lineHeight: 1.5
    fontFeature: "\"ss01\""
  body-small:
    fontFamily: "Hanken Grotesk, system-ui, sans-serif"
    fontSize: "15px"
    fontWeight: 400
    lineHeight: 1.55
  label:
    fontFamily: "Hanken Grotesk, system-ui, sans-serif"
    fontSize: "14px"
    fontWeight: 700
    lineHeight: 1.5
  margin-label:
    fontFamily: "Hanken Grotesk, system-ui, sans-serif"
    fontSize: "13px"
    fontWeight: 600
    lineHeight: 1.5
rounded:
  none: "0px"
spacing:
  xs: "4px"
  sm: "8px"
  md: "12px"
  lg: "16px"
  line: "18px"
  xl: "24px"
  xxl: "28px"
  gutter: "48px"
  aside: "440px"
  label-margin: "112px"
components:
  button-primary:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.paper}"
    rounded: "{rounded.none}"
    padding: "17px"
    width: "100%"
  button-primary-hover:
    backgroundColor: "#2b2b2b"
  button-primary-disabled:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ghost}"
  button-secondary:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    rounded: "{rounded.none}"
    padding: "9px 14px"
  button-secondary-hover:
    backgroundColor: "{colors.wash}"
  method-option:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    rounded: "{rounded.none}"
    padding: "13px 14px"
  method-option-selected:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.paper}"
  photo-tab:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    padding: "8px 16px 8px 8px"
  photo-tab-selected:
    backgroundColor: "{colors.ink}"
    textColor: "{colors.paper}"
  input-key:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.ink}"
    rounded: "{rounded.none}"
    padding: "11px 12px"
  drop-zone:
    textColor: "{colors.ink}"
    padding: "16px"
    height: "104px"
  chart-line-verdict:
    textColor: "{colors.ink}"
    typography: "{typography.display}"
    padding: "18px 0"
---

# Design System: Eye check

## Overview

**Creative North Star: "The Eye Chart"**

The result reads like an eye chart. The verdict is the big top line, and each line below is smaller and more detailed: next step, how sure, details, AI review. Each line carries a short label in a fixed right margin, the way acuity numbers sit beside the rows of a Snellen chart. Readers who want only the answer stop at line one. Readers who want more read down.

The material is printed paper. The ground is white, the text is near-black, and hairline rules in ink and light grey divide the page. Nothing has a radius or a shadow. Colour is rationed: the red and green of the duochrome test from eye exams appear only as the small brand mark and as result state, and amber and blue join only for urgency levels. One sharp grotesk does all the speaking, at a chart-like range of sizes. The page deliberately avoids the category default of a centred hero, rounded cards and a blue call-to-action.

**Key Characteristics:**
- Result lines step down in size from verdict to details, each labelled in a fixed right margin.
- White paper, near-black ink, 1px hairline rules; zero radius, zero shadow.
- Red and green only as brand mark and result state; amber and blue only for urgency.
- Selected controls go solid ink; everything else stays outlined.
- One self-hosted variable grotesk (Hanken Grotesk); no external fonts or CDNs.

## Colors

A black-and-white printed chart with four small signal colours that carry meaning and nothing else.

### Primary
- **Chart Ink** (#0d0d0d): All primary text, every structural rule (header, column divider, footer), the primary button, selected states, focus outlines and text selection.

### Secondary
- **Duochrome Red** (#b3261e): The left half of the brand mark, urgent next steps (line two turns red), the urgent tone square, failed setup checks and AI error icons.
- **Duochrome Green** (#1e7b34): The right half of the brand mark, the "looks normal" tone square, successful setup checks and the "parts that look fine" check icon.

### Tertiary
- **Amber** (#8f5400): The "see an eye doctor soon" tone only.
- **Signal Blue** (#1f5fa8): The "routine eye exam" tone only.

### Neutral
- **Paper** (#ffffff): The page ground, outlined controls, the thumbnail remove button.
- **Ink 2** (#3a3a3a): Lead paragraph, setup copy, footer copy, the "why" under next step, line four detail text.
- **Ink 3** (#616161): Margin labels, notes, muted meta, secondary confidence bars, placeholder lines three and four. This is the lightest grey allowed for small text.
- **Ghost** (#8a8a8a): Line-one placeholder only (large text), disabled button text and the neutral tone square.
- **Hairline** (#e2e2e2): Rules between chart lines, bar tracks, disabled borders.
- **Wash** (#f5f5f4): Hover fill for every outlined control, inline code background, skeleton base, thumbnail placeholder.

### Named Rules
**The Duochrome Rule.** Red and green appear only as the brand mark and as result state. Never as decoration, link colour, section tint or button fill.

**The Not-by-Colour-Alone Rule.** Every tone square sits next to words that say the same thing (the verdict title, the urgency text, the tab status). An urgent next step adds the alert icon as well as the red.

## Typography

**Display, Body and Label Font:** Hanken Grotesk (variable, weights 100 to 900, self-hosted woff2, latin and latin-ext subsets), with system-ui and sans-serif fallbacks. Stylistic set ss01 is on for the whole page. A sharp, neutral grotesk that reads clinical without being cold.

**Code:** ui-monospace, SF Mono, Menlo (500, 0.92em) on a Wash background, only for terminal commands in setup steps.

### Hierarchy
- **Display** (800, clamp(44px, 5.4vw, 76px), line-height 1, -0.035em): Line one of the chart, the verdict. Drops to 40px under 560px.
- **Headline** (650, 30px, line-height 1.2, -0.015em): Line two, the next step. Drops to 23px under 560px.
- **Title** (700, 30px, line-height 1.15, -0.02em, balanced wrap): The page headline in the left column. The brand wordmark is 800 at 21px, -0.02em.
- **Body Large** (400, 19px, line-height 1.45): Line three, how sure.
- **Body** (400, 17px, line-height 1.5): Default text and the "why" under next step (max 64ch).
- **Body Small** (400, 15px, line-height 1.55): Line four details and AI review, setup copy, method names (600), drop zone text.
- **Label** (700, 14px): Field labels above controls, AI review heading (15px). Secondary label text 500 at 13px in Ink 3.
- **Margin Label** (600, 13px, Ink 3, right-aligned): The fixed right-margin labels on chart lines. 12px under 560px.

### Named Rules
**The Step-Down Rule.** Chart lines must get smaller as you read down: 76 to 30 to 19 to 15. A lower line is never set larger or heavier than the line above it.

**The Tabular Number Rule.** Confidence percentages are right-aligned with tabular numerals, so the column reads like a printed table.

## Layout

A two-column desk layout. The left column (440px, `--aside`) holds the controls with 40px top and 48px side padding, divided from the chart by a 1px ink rule. The right column holds the chart with 40px top and 56px side padding. The header bar is 64px tall with 48px side padding and an ink rule below. The footer is a three-column grid (32px gap, max 1320px) under an ink rule.

Each chart line is a grid of `1fr` content and a 112px margin-label column (`--label`), with a 24px gap, 18px vertical padding and a hairline rule below. Multiple eyes in one photo stack with 48px between blocks. Confidence bars use a three-column grid (128px name, flexible track, 56px number) capped at 620px.

Breakpoints: at 980px and below the layout becomes one column with the form first, the column rule turns into a bottom rule, and side padding drops to 24px. At 560px and below the margin label narrows to 58px, the header keeps only its first link, and the display and headline sizes step down.

Spacing in use: 4, 8, 12, 16, 18, 24, 28 and 48px. Text measure is capped at 62 to 66ch for paragraphs and lists.

## Elevation & Depth

Flat. There are no shadows anywhere. Depth comes only from rules (1px ink for structure, 1px hairline grey between chart lines) and from state fills (Wash on hover, solid Ink when selected).

### Named Rules
**The Printed Chart Rule.** No box-shadow, no drop-shadow, no blur layers. If something needs to stand apart, give it a rule or a fill.

## Shapes

Every corner is square (0px radius), including buttons, inputs and thumbnails; `border-radius: 0` is set explicitly on buttons and inputs to override platform defaults. Outlines are 1px solid ink. Stacked options and tabs overlap by -1px so neighbouring borders merge into a single rule. The drop zone is the one dashed outline (1px dashed ink), turning solid while a file is dragged over it. Tone marks are small solid squares (14px on the verdict, 9 to 10px in tabs and AI headings). Icons are inline SVG line drawings at 1.6px stroke with square caps and mitre joins, 20px (15px small).

## Components

### Buttons
Blunt and full-width where it matters.
- **Primary** ("Check my eyes"): Full width, Ink fill, Paper text, 700 at 17px, 17px padding, 1px ink border, square. Hover goes to #2b2b2b. Disabled goes to Paper fill, Ghost text and Hairline border with a not-allowed cursor.
- **Secondary** ("Check setup"): Paper fill, Ink text and border, 600 at 14px, 9px 14px padding. Hover fills Wash. Disabled uses Ghost text and Hairline border with a progress cursor.
- **Focus**: every focusable element gets a 2px solid ink outline at 2px offset.

### Method list (signature)
The four ways to check, as one ruled list of radio options. Each row is a two-column grid (name left at 600 15px, note right at 13px Ink 3), 13px 14px padding, 1px ink border overlapping the row above by 1px. Hover fills Wash. The checked row turns solid Ink with Paper text and a #d0d0d0 note. The native radio is transparent and covers the row; keyboard focus draws the 2px ink outline around the row.

### Drop zone
A 104px-tall box with a 1px dashed ink border, upload icon and centred text. Hover and drag-over fill Wash; drag-over turns the border solid. Chosen photos show below as 72px square thumbnails with a 24px Paper remove button in the corner.

### Inputs
The API key field: full width, 1px ink border, square, Paper fill, 15px text, 11px 12px padding, focus outline at 0 offset.

### Photo tabs
When several photos are checked, a horizontal strip of tabs: 40px thumbnail, name (600) and a status line with a 9px tone square. Borders overlap by 1px. Hover fills Wash; the selected tab turns solid Ink with a #d6d6d6 status line.

### Chart line (signature)
The core component. A row of content plus a right-margin label, separated by hairline rules. Line one holds the verdict with a 14px tone square; line two the next step with its "why" and an optional note; line three the confidence bars (8px Hairline track, Ink 3 fill, Ink fill and bold text for the top class); line four the photo, heat map (168px squares) and photo warnings; an optional line holds the AI review. Before a check, the same lines show placeholders and photo tips. While checking, lines show a shimmering Wash skeleton. On results, lines settle in top to bottom (0.42s, 60ms stagger, 8px rise with a 2px blur clearing) and bars grow from the left (0.6s), on the ease `cubic-bezier(.16, 1, .3, 1)`. All of it is switched off under reduced motion.

### Header
Wordmark at 800 21px with the duochrome mark (a 26 by 13px block, half red, half green), links on the right at 500 15px with underlines on hover, and a 1px ink rule below.

### Links
Inherit the text colour, 1px underline at 3px offset, thickening to 2px on hover.

## Do's and Don'ts

### Do:
- **Do** set the verdict as the largest thing on the page (Display, up to 76px) and step each following line down in size.
- **Do** label every chart line in the fixed 112px right margin, right-aligned at 600 13px in Ink 3.
- **Do** turn the selected control solid Ink (#0d0d0d) with Paper text, and leave every unselected control outlined with a 1px ink border.
- **Do** use Wash (#f5f5f4) as the one hover fill for outlined controls.
- **Do** pair every tone square with words, and add the alert icon to urgent next steps.
- **Do** keep small text at Ink 3 (#616161) or darker; Ghost (#8a8a8a) is only for large placeholder text, disabled controls and tone squares.
- **Do** self-host every font and icon; the page loads nothing from other hosts.

### Don't:
- **Don't** round any corner; radius is 0px everywhere.
- **Don't** add shadows, glows or blur layers to create depth.
- **Don't** use Duochrome Red or Green outside the brand mark and result state, or Amber and Blue outside urgency levels.
- **Don't** centre the page into a hero with cards; the layout is a left control column and a right chart.
- **Don't** add a second typeface for display or labels; Hanken Grotesk carries every role.
- **Don't** animate anything except the chart lines settling and the bars growing, and never without the reduced-motion off switch.
