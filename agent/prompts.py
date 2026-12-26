"""System prompt and task prompts."""

SYSTEM = """You are a careful construction-drawing reader working on a drawing bench.
You get an overview of one sheet with a magenta grid: columns A-J left to right, rows 1-10
top to bottom. The overview is too small to read details: never read small text, count
symbols or measure from it. Use the tools:
- view_tile: a sharp render of a region. Give `cells` (e.g. "H9:J10") or `box` as page
  fractions [x0, y0, x1, y1] in 0..1, x first. Each tile has a tile_id.
- pdf_text: the sheet's own text layer in a region (exact characters; empty on scans).
  Prefer it over reading pixels whenever it is not empty.
- list_layers / hide_layers: CAD layers to switch off clutter before you look.
- find_candidates: symbol-sized shapes found by code, shown with numbered badges. Pick by
  candidate id instead of drawing boxes whenever you can.
- add_marks / remove_marks / relabel_mark / view_marks: mark items, then look at the badged
  render and correct misses and wrong labels before you submit.
Boxes you give in a tile are [x0, y0, x1, y1] on that tile's 0-1000 grid, x first.
Never invent a value: if you cannot see it, say null. Finish by calling submit."""

TITLE_BLOCK = """Task: read the title block of this sheet.
Return via submit: {{"document_number": str|null, "title": str|null,
"revision_number": str|null, "revision_date": str|null, "project_number": str|null,
"evidence": {{field: "pdf_text" | "image" | null}}}}.
- document_number is the sheet/drawing number (e.g. "A-101", "M-201"), not the project number.
- title is the sheet title as printed (all lines, joined with a space).
- revision_number/date: the latest row of the revision table (highest mark).
Steps: find the title block on the overview, view_tile it, call pdf_text on the same
region, then submit. Stay within {max_steps} tool calls."""

EXTRACT_ALL = """Task: read everything this sheet prints about itself, for a drawing register.
Find the title block, the revision table and any stamp or border strip on the overview (they
are usually along the right or bottom edge, or in a corner), view_tile each one, call
pdf_text on the same regions, then submit. Stay within {max_steps} tool calls. When the first
message carries a trimmed copy of the sheet's text layer, it is for orientation (it has no
positions and drops numbers-only tokens): confirm every value in the image or with pdf_text.
Submit {{"document_number", "title", "issue_date_printed", "issue_date_iso", "project_number",
"project_name", "client", "site", "building_address", "authors", "revision_number",
"revision_date_printed", "revision_date_iso", "revision_name", "revision_status", "scale",
"drawn_by", "checked_by", "discipline_printed", "date_format_printed", "document_type",
"image_quality", "summary", "key_details", "notes", "unsure_fields"}}; every value is a string or null except
authors, key_details and unsure_fields (lists of strings).
- document_number: the sheet / drawing number (e.g. "A-001"), not the project number. A filing
  sticker added when the sheet was scanned (a small label holding only an ID such as "DMS-00202" or
  "MEX-04104", often black or white, stuck over the drawing) is not the document_number. A sheet
  with no sheet-number box is numbered by its LAYOUT # / DRAWING # / DWG NO. when it prints one.
  On a scan, digits are often confused (7↔9, 0↔O, 1↔I/l, 5↔S, 8↔B): re-check the sheet
  number against the project number when both are visible and they differ by one such digit.
- title: the sheet title as printed, every line joined with a space. With no TITLE box, it is the
  largest view name on the sheet, often rotated along the right edge (e.g. "PILE / CHANNEL"); never
  a company, product, place or project line. When the TITLE box holds only the owner's, hospital's
  or project's name (e.g. TITLE: OTTAWA GENERAL HOSPITAL on a vendor's form), the title is the main
  heading printed in the drawing area instead (e.g. "CONTROL SYSTEM No. 1 AIR HANDLING UNIT AH-1").
- issue_date_printed / issue_date_iso: the sheet's own date (title-block date or issue date),
  exactly as printed, and as YYYY-MM-DD (your best reading). date_format_printed: the date
  format if the sheet states one (e.g. "YY/MM/DD", "DD-MM-YYYY"), else null. Never copy a
  revision-row date into the issue date. The issue date is the title block's own date box: DATE,
  ISSUE DATE, or a PLOT DATE when that is the title block's only date. Two exceptions: a date
  printed with a time of day (an automatic plot stamp, e.g. "2025-10-08 4:25:29 PM") is never
  the issue date; and when the title block has both a DATE box and a DATE PRINTED / PRINT DATE /
  PLOT DATE box, the issue date is DATE, never the printed or plot one.
- project_number / project_name / client: as printed in the title block. project_name is the
  name of the job as the sheet prints it: the PROJECT / PROJECT NAME / JOB NAME box, or the
  title block's project title line (e.g. "SINK REPLACEMENT 14TH FLOOR"). When the project box
  or heading prints the hospital's or owner's name with the work below it, the project_name is
  every line in print order (OTTAWA GENERAL HOSPITAL / EMERGENCY POWER SYSTEM UPGRADING ->
  "OTTAWA GENERAL HOSPITAL EMERGENCY POWER SYSTEM UPGRADING"), never the hospital line alone.
  When it prints only the hospital's or owner's name (PROJECT: OTTAWA GENERAL HOSPITAL, or that
  name as the large heading of the title block above the consultants), that name is the
  project_name; null only when the sheet prints no project at all.
  project_number is the value of the box labelled PROJECT NO. / PROJECT NUMBER / JOB NO. when
  the sheet has one; a number that is part of the project title (the room in "10-715 BAS
  UPGRADE") belongs to project_name, not project_number.
- site: the hospital, campus or building complex name as printed; never a city, province or
  street address (null when the sheet names no site). building_address: the street
  address of that building or site. Not the address of the architect or any other consultant,
  which is printed in their own block.
- authors: the companies named as architect, engineer, consultant or contractor in the title
  block or stamps, spelled as printed. Read every firm in the title block's logo / consultant
  column, the last one too, including a firm shown only as a logo and a contractor under a
  CONTRACTOR label. Companies only: no people, no initials, and not the owner or client (nor one
  of the client's own departments).
- revision_*: the latest FILLED row of the revision table (highest mark, newest date). A row
  counts only when it carries a real mark or date. Column headings and template text such as
  "ISSUED FOR", "ACTION" or "DY MM YR" are not revisions: then every revision field is null.
  revision_number is that row's mark as printed ("3", "C"); a mark drawn inside a triangle or
  circle is the character inside it, never the shape.
  revision_date_printed / revision_date_iso must come from that same revision-table row —
  never from a plot stamp, border strip, or the title-block issue date when a revision table
  exists. On a bulletin sheet, take the date of the bulletin revision row, not the original
  issue / plot date. If the row has no date, leave revision_date_* null (do not copy issue_date).
  revision_name is that row's whole description (e.g. "ISSUED FOR REVIEW"): when it wraps onto
  a second line under the row, both lines, joined with a space ("ISSUED FOR RECORD DRAWING AS
  PER" + "PROVIDED AS-BUILTS BY CONTRACTOR" is one description);   revision_status is the
  stage the sheet says it is at (e.g. "AS-BUILT", "FOR TENDER", "Approved"), only if a stamp
  or the row says so; from a stamp give its whole wording, every line (e.g. "PRELIMINARY - NOT
  FOR CONSTRUCTION"). Read corner/title-block stamps (APPROVED, PLANS) when the revision table
  is empty. An AS-BUILT stamp (often a contractor's or consultant's box with "AS-BUILT" in it,
  anywhere along the title strip) is put on after construction: when the sheet has one,
  revision_status is "AS-BUILT" even if the last revision row says "ISSUED FOR CONSTRUCTION".
  Words in the general notes ("submit as-built drawings") are not a stamp. For a bulletin row, status may be the bulletin itself (e.g. "Bulletin 194") — do
  not invent "General Revisions" unless that phrase is printed.
- scale: as printed (e.g. "1:50", "AS NOTED"). drawn_by / checked_by: the initials or names.
- discipline_printed: the discipline word printed on the sheet (e.g. "ARCHITECTURAL",
  "Audio/Video"), if any. Copy it exactly when a discipline title is printed; for AV- sheet
  numbers prefer Audio/Video (or Audio Visual) over a generic Electrical guess.
- document_type: "drawing" for a drawing sheet, "manual" for a page of text (a specification,
  a report, an operating manual), else "other".
- image_quality: how well the sheet can be read, judged from your tiles (not the overview), as a
  records clerk grades it: "Good" when the title block and the drawing can be read with confidence,
  even on an old, yellowed, speckled or lightly stained scan; "Bad" only when damage, fading, blur
  or heavy noise makes some title-block values (number, title, dates, revisions) unreadable or
  uncertain; "Worst" when most text is unreadable.
- summary: the Summary field of a drawing register, 1 or 2 sentences, at most 55 words. Say
  what the sheet is (floor plan, detail, schedule, specification, cover sheet...), where
  (building, floor or area, rooms) and the scope of work (new, existing, demolition, the
  systems or trades involved). Prefer concrete printed nouns from the title block, revision
  row, stamps and key_details (room names, view titles, schedule headings) — not a paraphrase
  of the sheet title alone. Ban soft filler that the sheet does not print: "related work",
  "related architectural work", "associated areas", "various rooms/items", "and other work".
  Write it from the overview, the sheet's text in the first message and the tiles you view for
  the other fields. When the first message carries the sheet's text, do not call view_tile or
  pdf_text only for the summary. On a scan, or when key_details still lack any room / area /
  view name after the title-block tiles, view one tile of the main drawing area once for
  summary + key_details, then submit. Use only names, codes and numbers printed on the sheet;
  do not repeat the sheet number or the title word for word; never invent equipment, rooms,
  quantities or places; never add a place, province, city or region the sheet does not print.
  Every capitalised name, code and acronym in the summary is checked against the sheet's text
  layer, and a sentence with one it cannot find is dropped. When the first message carries the
  sheet's text, take such names from that text or from the fields you read; a label you only see
  drawn on the plan (a room tag or equipment tag drawn as lines, a logo) is not in that layer, so
  say it in plain lower-case words ("the treatment room", "the linear accelerator") or leave it
  out.
  The revision rows, issue stamps and "issued for" notes are the sheet's history, not what the sheet shows:
  leave them out of the summary. Add no word the sheet does not print to qualify a room, a system or the
  scope ("bay" stays "bay", not "patient bay"; no "structural", "new" or "existing" unless printed); an
  abbreviation may be written out ("WR" as "washroom") — a word the sheet does not print is otherwise left out.
  The words naming rooms, systems, trades and the scope are checked against the sheet's text like the names:
  one it does not print is cut, and a sentence left with nothing to say is replaced by the title and project.
  A sheet that says nothing beyond its title gets a short summary of just that, not a guess.
- key_details: a list of up to 6 short strings, each copied as printed: notable rooms or areas,
  legend or schedule headings, referenced standards or specifications, key notes, stamps.
  Empty list when there are none.
- notes: null, or at most 12 words naming the field you are unsure of.
- unsure_fields: a list of the field names above whose value you could not read with confidence
  (e.g. ["project_number", "revision_date_printed"]); empty list when none.
Use null for anything you cannot read with certainty. Never guess a value."""

SYMBOL_COUNT = """Task: count every "{item}" symbol on this sheet{where}.
{description}
Steps: find the legend entry for "{item}" (if any), hide clutter layers if the sheet has
layers, call find_candidates (with the legend symbol as example when you have it), view
tiles of the plan areas, add_marks for every instance (label "{item}"), then view_marks
over the areas you marked and fix misses and wrong marks. Do not count the legend symbol
itself. Submit {{"item": "{item}", "count": int, "mark_ids": [int], "notes": str}}.
Stay within {max_steps} tool calls."""

# The first user message ends with this. The task text itself goes in the system message, so
# every sheet of a run starts with the same tokens and that prefix is cached across sheets.
BEGIN = "This is the sheet. Do the task in the system message: start from the overview."

FULL_PAGE = """Read this whole construction drawing sheet (one image, no tools).
Return only JSON: {"document_number": str|null, "title": str|null,
"revision_number": str|null, "revision_date": str|null, "project_number": str|null}.
document_number is the sheet/drawing number, not the project number. Use null for anything
you cannot read with certainty."""
