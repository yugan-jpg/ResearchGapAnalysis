# Research+ design system

Research+ should feel like a well-organized academic reading room. A navy masthead frames a quiet workspace, and white reading panes keep the research and source quotations in focus.

## Workspace and interaction

- **Paper Library** pairs a compact, ruled catalogue with a selection and provenance pane. On mobile, the scope control and selected-paper action sit above the catalogue.
- **Analysis** places the run form beside a nine-stage checklist. The run status and available action have priority. A saved or active run places progress first on mobile.
- **Results** pairs the ranked index with a reading pane for the research question, evidence, assessments, and scoring factors. On a narrow screen, the index and reading pane stack.
- Selection and focus remain visible. Source links open the Evidence tab and focus the matching quotation. Hover transitions are limited to 140 ms and honor reduced-motion preferences.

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

Use Georgia for the wordmark, page headings, research questions, and quotations. Use Segoe UI with system fallbacks for controls, labels, and body text. Body copy uses 15 px type and a 1.5 line height. Page headings use 32–40 px type. Metadata uses 12–13 px type.

Space on a 4 px increment. Use 12 px between row contents, 20–24 px within reading panes, and 24–32 px between workspace regions. Prefer thin rules and 4–8 px corners. Primary buttons use a solid blue fill, secondary buttons use a subtle outline, and links stay visibly distinct. Use readable status text alongside color, a clear focus ring, and comfortable touch targets. Empty and error states offer the next relevant action. Advisory scores use a 100-point scale. Citations preserve exact quotations and one-based page numbers.
