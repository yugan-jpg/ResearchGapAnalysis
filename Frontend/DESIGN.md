# Research+ design system

Research+ should feel like a well-organized academic reading room. A dark masthead frames a quiet workspace, and reading panes keep the research and source quotations in focus.

## Workspace and interaction

- **Paper Library** pairs a compact, ruled catalogue with a selection and provenance pane. On mobile, the scope control and selected-paper action sit above the catalogue.
- **Analysis** places the run form beside a nine-stage checklist. The run status and available action have priority. A saved or active run places progress first on mobile.
- **Results** pairs the ranked index with a reading pane for the research question, evidence, assessments, and scoring factors. Research questions use 21–25 px Georgia with generous line spacing. On a narrow screen, the index and reading pane stack.
- Selection and focus remain visible. Source links open the Evidence tab and focus the matching quotation. Hover transitions are limited to 140 ms and honor reduced-motion preferences.
- **Sign in** uses a centered panel up to 640 px wide with a ruled border, an underlined Research+ wordmark, and 54 px fields and actions. A plain background and distinct control surfaces carry the light and dark palettes. The full-width masthead contains only the theme toggle. The workspace masthead retains the same toggle alongside the session action.

## Tokens

| Role | Value |
| --- | --- |
| Masthead and primary ink | `#14283f` |
| Primary action and active selection | `#285985` |
| Workspace | `#f1f3f5` |
| Reading surface | `#ffffff` |
| Secondary ink | `#4d5c6b` |
| Rules | `#d5dde5` |
| Success, attention, and failure ink | `#225341`, `#735019`, `#8c3c37` |

Light is the default. All pages share the selected theme. Dark mode uses charcoal reading surfaces and neutral text, with blue reserved for actions, links, focus and selection. Controls and links use related shades for contrast.

| Dark role | Value |
| --- | --- |
| Workspace | `#16191d` |
| Masthead | `#101317` |
| Cards and panels | `#20252b` |
| Inputs | `#191d22` |
| Rules | `#39434d` |
| Primary text | `#e8ecf1` |
| Secondary text | `#a0aab5` |
| Interactive accent | `#527fa8` |

Use Georgia for the wordmark, page headings, research questions, and quotations. Use Segoe UI with system fallbacks for controls, labels, and body text. Body copy uses 15 px type and a 1.5 line height. Page headings use 32–40 px type. Metadata uses 12–13 px type.

Space on a 4 px increment. Use 12 px between row contents, 20–24 px within reading panes, and 24–32 px between workspace regions. Prefer thin rules and 4–8 px corners. Primary buttons use a solid blue fill, secondary buttons use a subtle outline, and links stay visibly distinct. Use readable status text alongside color, a clear focus ring, and comfortable touch targets. Empty and error states offer the next relevant action. Advisory scores use a 100-point scale. Citations preserve exact quotations and one-based page numbers.
