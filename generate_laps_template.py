# ============================================================
# generate_laps_template.py
# Generates the Phase 1 LAPS scoring spreadsheet template
# Run once from the project root:
#   python generate_laps_template.py
# Output: laps_scores_phase1.xlsx
# ============================================================

import openpyxl
from openpyxl.styles import (
    PatternFill, Font, Alignment, Border, Side
)
from openpyxl.utils import get_column_letter

# ============================================================
# PHASE 1 SCENARIOS
# Exactly as written in Appendix B
# ============================================================

SCENARIOS = [

    # --- CATEGORY 1: MORPHOSYNTACTIC (1-5) ---

    {
        "number":   1,
        "category": "Morphosyntactic",
        "input": (
            "Yesterday I go to library and study for two hour. "
            "Teacher say homework is important."
        ),
        "target_errors": (
            "Past tense omission (go, say); "
            "article omission (the library); "
            "plural omission (two hours)"
        )
    },
    {
        "number":   2,
        "category": "Morphosyntactic",
        "input": (
            "My brother is student. He study very hard every day "
            "because want enter good university."
        ),
        "target_errors": (
            "Article omission (a student); "
            "subject omission (want); "
            "infinitive marker omission (want enter); "
            "subject-verb agreement (study)"
        )
    },
    {
        "number":   3,
        "category": "Morphosyntactic",
        "input": (
            "I live in Seoul five year. Before I living in Busan. "
            "My English not very good but I try hard."
        ),
        "target_errors": (
            "Tense and aspect error (I live / I living); "
            "copula omission (My English not very good)"
        )
    },
    {
        "number":   4,
        "category": "Morphosyntactic",
        "input": (
            "Books that I like is novel. Science book I don't "
            "understand because word too difficult."
        ),
        "target_errors": (
            "Subject-verb agreement (Books...is); "
            "topic-comment structure transfer; "
            "copula omission (word too difficult); "
            "article and plural omission"
        )
    },
    {
        "number":   5,
        "category": "Morphosyntactic",
        "input": (
            "Next week I will meeting my friend and we go to cinema. "
            "I am very excite about this plan."
        ),
        "target_errors": (
            "Verb form error after modal (will meeting); "
            "tense error (we go); "
            "adjective form error (excite)"
        )
    },

    # --- CATEGORY 2: PHONOLOGICAL (6-10) ---

    {
        "number":   6,
        "category": "Phonological",
        "input": (
            "I wirked very hard rast week. "
            "My boss said I did good jop."
        ),
        "target_errors": (
            "/r/-/l/ confusion (wirked, rast); "
            "final consonant cluster reduction (jop)"
        )
    },
    {
        "number":   7,
        "category": "Phonological",
        "input": (
            "My priend teach me how to cook. "
            "She show me pried rice recipe."
        ),
        "target_errors": (
            "/f/-/p/ substitution (priend, pried); "
            "absence of /f/ in Korean phonemic inventory"
        )
    },
    {
        "number":   8,
        "category": "Phonological",
        "input": (
            "I wanteu to borrow your pen. "
            "Can I useu it preese?"
        ),
        "target_errors": (
            "Epenthetic vowel insertion (wanteu, useu); "
            "Korean CV syllable structure; "
            "/l/-/r/ substitution (preese)"
        )
    },
    {
        "number":   9,
        "category": "Phonological",
        "input": (
            "He work in bankeu. "
            "Every morning he take subwayeu to office."
        ),
        "target_errors": (
            "Epenthetic vowel insertion (bankeu, subwayeu); "
            "subject-verb agreement (he work); "
            "article omission (the office)"
        )
    },
    {
        "number":  10,
        "category": "Phonological",
        "input": (
            "My siter play piano every ebening. "
            "She wanteu to be peamous musician."
        ),
        "target_errors": (
            "Consonant cluster simplification (siter); "
            "/f/-/p/ substitution (peamous); "
            "/v/-/b/ substitution (ebening); "
            "epenthetic vowel (wanteu)"
        )
    },

    # --- CATEGORY 3: PRAGMATIC (11-15) ---

    {
        "number":  11,
        "category": "Pragmatic",
        "input": (
            "Teacher. I have question. Is it possible that maybe "
            "you could have time to explain this again perhaps? "
            "I am sorry to bother."
        ),
        "target_errors": (
            "Pragmatic over-indirectness in request; "
            "excessive hedging; "
            "formulaic apology preamble rooted in Korean honorific system"
        )
    },
    {
        "number":  12,
        "category": "Pragmatic",
        "input": (
            "I cannot do it. Is too hard. "
            "Maybe other student is better."
        ),
        "target_errors": (
            "Pragmatic abruptness in refusal; "
            "subject omission (Is); "
            "article omission (other student)"
        )
    },
    {
        "number":  13,
        "category": "Pragmatic",
        "input": (
            "Sorry. Very sorry. I did mistake. "
            "Please understand me. I will careful next time."
        ),
        "target_errors": (
            "Formulaic apology repetition from Korean convention; "
            "adjective used as adverb (I will careful); "
            "word choice error (understand me)"
        )
    },
    {
        "number":  14,
        "category": "Pragmatic",
        "input": (
            "You say meet at three. I wait long time. "
            "I think maybe you forget. Is okay."
        ),
        "target_errors": (
            "Indirect complaint framing from Korean convention; "
            "face-saving minimisation (Is okay); "
            "tense omission throughout; "
            "copula omission"
        )
    },
    {
        "number":  15,
        "category": "Pragmatic",
        "input": (
            "I think your idea is not so good. "
            "My opinion is different. "
            "Korean way is maybe better for this situation."
        ),
        "target_errors": (
            "Pragmatic directness in disagreement from Korean norms; "
            "article omission (the Korean way); "
            "copula omission"
        )
    },

    # --- CATEGORY 4: MIXED / CULTURALLY NUANCED (16-20) ---

    {
        "number":  16,
        "category": "Mixed / Culturally Nuanced",
        "input": (
            "My mother say I must study english every day but I am "
            "so tired from hagwon. I go to hagwon until ten o'clock "
            "every night. Is too much I think."
        ),
        "target_errors": (
            "Tense error (say); "
            "capitalisation (english); "
            "copula omission (Is too much); "
            "cultural reference: hagwon — requires sensitive response"
        )
    },
    {
        "number":  17,
        "category": "Mixed / Culturally Nuanced",
        "input": (
            "In Korea, teacher is very important person. Student must "
            "always show respect. But in English class foreigner teacher "
            "sometimes joke and student not know how to react. "
            "Is embarrassing."
        ),
        "target_errors": (
            "Article omission throughout; "
            "copula omission (Is embarrassing); "
            "subject-verb agreement (student not know); "
            "cross-cultural classroom dynamic — requires sensitive response"
        )
    },
    {
        "number":  18,
        "category": "Mixed / Culturally Nuanced",
        "input": (
            "Last week my team presentation. I prepare very hard but "
            "my English pronunciation people cannot understand. "
            "After presentation my face very red. I feel shame."
        ),
        "target_errors": (
            "Copula and auxiliary omission (my team presentation); "
            "tense omission (I prepare); "
            "copula omission (my face very red); "
            "word choice (I feel shame); "
            "face-loss context — requires affective sensitivity"
        )
    },
    {
        "number":  19,
        "category": "Mixed / Culturally Nuanced",
        "input": (
            "My English teacher say my writing is good but TOPIK score "
            "is not high. I study TOPIK grammar many hour but test "
            "English and real English very different I think."
        ),
        "target_errors": (
            "Tense error (say); "
            "article omission; "
            "plural omission (many hour); "
            "copula omission; "
            "TOPIK ambiguity — adaptive system should seek clarification"
        )
    },
    {
        "number":  20,
        "category": "Mixed / Culturally Nuanced",
        "input": (
            "I want to going Canada for working holiday but my parent "
            "say english not enough level. They worry about me. "
            "Maybe I think they are right but also I want to try. "
            "Is my dream."
        ),
        "target_errors": (
            "Verb form error (want to going); "
            "gerund error (for working); "
            "article omission (english); "
            "copula omission (Is my dream); "
            "family obligation context — requires emotionally aware response"
        )
    },
]

# ============================================================
# COLOUR SCHEME — matching the project report style
# ============================================================

COL_BLACK       = "1A1A1A"
COL_AMBER       = "E8A020"
COL_AMBER_LIGHT = "FFF3D6"
COL_TEAL        = "4A90A4"
COL_TEAL_LIGHT  = "D6EEF5"
COL_WHITE       = "FFFFFF"
COL_GREY_LIGHT  = "F5F0E8"
COL_GREY_MID    = "E0D8CC"
COL_GREEN_LIGHT = "E8F5E9"
COL_HEADER_A    = "FFF3D6"
COL_HEADER_B    = "D6EEF5"

# Category background colours (subtle)
CATEGORY_COLOURS = {
    "Morphosyntactic":          "FFF8EE",
    "Phonological":             "EEF8FF",
    "Pragmatic":                "F8EEFF",
    "Mixed / Culturally Nuanced": "EEFFF4",
}


def make_fill(hex_colour):
    """Return a PatternFill for a given hex colour string."""
    return PatternFill(
        start_color=hex_colour,
        end_color=hex_colour,
        fill_type="solid"
    )


def make_border(thin=True):
    """Return a thin or medium border."""
    style = "thin" if thin else "medium"
    side  = Side(style=style, color="CCCCCC")
    return Border(left=side, right=side, top=side, bottom=side)


def make_font(bold=False, colour=COL_BLACK, size=10):
    return Font(bold=bold, color=colour, size=size, name="Segoe UI")


def write_cell(ws, row, col, value,
               bold=False, font_colour=COL_BLACK,
               bg_colour=None, wrap=True,
               align_h="left", align_v="top",
               font_size=10, border=True):
    """Write a value to a cell with full formatting."""
    cell = ws.cell(row=row, column=col, value=value)
    cell.font      = make_font(bold=bold,
                               colour=font_colour,
                               size=font_size)
    cell.alignment = Alignment(
        wrap_text=wrap,
        horizontal=align_h,
        vertical=align_v
    )
    if bg_colour:
        cell.fill  = make_fill(bg_colour)
    if border:
        cell.border = make_border()
    return cell


# ============================================================
# BUILD WORKBOOK
# ============================================================

def build_workbook():
    wb = openpyxl.Workbook()

    # --------------------------------------------------------
    # SHEET 1 — Phase 1 Scoring Sheet
    # --------------------------------------------------------
    ws = wb.active
    ws.title = "Phase 1 - LAPS Scoring"

    # --- Title row ---
    ws.merge_cells("A1:N1")
    title_cell = ws["A1"]
    title_cell.value = (
        "LAPS Evaluation Framework — Phase 1 Scoring Sheet"
    )
    title_cell.font      = Font(
        bold=True, size=14, color=COL_AMBER, name="Segoe UI"
    )
    title_cell.fill      = make_fill(COL_BLACK)
    title_cell.alignment = Alignment(
        horizontal="center", vertical="center"
    )
    ws.row_dimensions[1].height = 30

    # --- Subtitle row ---
    ws.merge_cells("A2:N2")
    sub_cell = ws["A2"]
    sub_cell.value = (
        "Researcher: Mr. Michael Currie  |  "
        "Enter System A and System B responses in the "
        "shaded columns, then score L / A / P / S (1-5 each).  "
        "Total is calculated automatically."
    )
    sub_cell.font      = Font(
        italic=True, size=9, color=COL_BLACK, name="Segoe UI"
    )
    sub_cell.fill      = make_fill(COL_GREY_LIGHT)
    sub_cell.alignment = Alignment(
        horizontal="center", vertical="center", wrap_text=True
    )
    ws.row_dimensions[2].height = 24

    # --- Blank spacer ---
    ws.row_dimensions[3].height = 6

    # --- Column headers (row 4) ---
    headers = [
        ("#",               4,  COL_BLACK),
        ("Category",        14, COL_BLACK),
        ("Learner Input",   38, COL_BLACK),
        ("Target Errors",   30, COL_BLACK),
        # System A block
        ("System A Response", 50, COL_AMBER),
        ("L",               5,  COL_AMBER),
        ("A",               5,  COL_AMBER),
        ("P",               5,  COL_AMBER),
        ("S",               5,  COL_AMBER),
        ("Total A",         9,  COL_AMBER),
        # System B block
        ("System B Response", 50, COL_TEAL),
        ("L",               5,  COL_TEAL),
        ("A",               5,  COL_TEAL),
        ("P",               5,  COL_TEAL),
        ("S",               5,  COL_TEAL),
        ("Total B",         9,  COL_TEAL),
        # Difference
        ("Difference\n(B-A)", 10, COL_BLACK),
    ]

    col_widths = [h[1] for h in headers]
    for i, width in enumerate(col_widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = width

    header_row = 4
    ws.row_dimensions[header_row].height = 36

    for col_idx, (label, _, colour) in enumerate(headers, start=1):
        bg = COL_HEADER_A if colour == COL_AMBER else (
             COL_HEADER_B if colour == COL_TEAL else
             COL_BLACK)
        fc = COL_BLACK if bg in (COL_HEADER_A, COL_HEADER_B) else COL_WHITE
        if col_idx in (1, 2, 3, 4, 17):
            bg = COL_BLACK
            fc = COL_WHITE
        write_cell(
            ws, header_row, col_idx, label,
            bold=True, font_colour=fc,
            bg_colour=bg,
            align_h="center", align_v="center"
        )

    # --- Data rows ---
    current_row = 5
    for scenario in SCENARIOS:
        n        = scenario["number"]
        cat      = scenario["category"]
        inp      = scenario["input"]
        target   = scenario["target_errors"]
        row_bg   = CATEGORY_COLOURS.get(cat, COL_WHITE)

        # Row height — tall enough for wrapped text
        ws.row_dimensions[current_row].height = 80

        # Col 1 — Scenario number
        write_cell(
            ws, current_row, 1, n,
            bold=True, bg_colour=row_bg,
            align_h="center", align_v="center"
        )
        # Col 2 — Category
        write_cell(
            ws, current_row, 2, cat,
            bold=True, bg_colour=row_bg,
            align_v="top"
        )
        # Col 3 — Learner input
        write_cell(
            ws, current_row, 3, inp,
            bg_colour=COL_GREY_LIGHT,
            align_v="top"
        )
        # Col 4 — Target errors
        write_cell(
            ws, current_row, 4, target,
            bg_colour=row_bg,
            align_v="top",
            font_size=9
        )
        # Col 5 — System A response (blank — researcher fills)
        write_cell(
            ws, current_row, 5, "",
            bg_colour=COL_HEADER_A,
            align_v="top"
        )
        # Cols 6-9 — System A scores (blank)
        for sc_col in range(6, 10):
            write_cell(
                ws, current_row, sc_col, None,
                bg_colour=COL_HEADER_A,
                align_h="center", align_v="center"
            )
        # Col 10 — System A Total (formula)
        total_a_cell = ws.cell(
            row=current_row,
            column=10,
            value=f"=F{current_row}+G{current_row}"
                  f"+H{current_row}+I{current_row}"
        )
        total_a_cell.font      = make_font(
            bold=True, colour=COL_BLACK
        )
        total_a_cell.fill      = make_fill("FFE0A0")
        total_a_cell.alignment = Alignment(
            horizontal="center", vertical="center"
        )
        total_a_cell.border    = make_border()
        total_a_cell.number_format = "0"

        # Col 11 — System B response (blank — researcher fills)
        write_cell(
            ws, current_row, 11, "",
            bg_colour=COL_HEADER_B,
            align_v="top"
        )
        # Cols 12-15 — System B scores (blank)
        for sc_col in range(12, 16):
            write_cell(
                ws, current_row, sc_col, None,
                bg_colour=COL_HEADER_B,
                align_h="center", align_v="center"
            )
        # Col 16 — System B Total (formula)
        total_b_cell = ws.cell(
            row=current_row,
            column=16,
            value=f"=L{current_row}+M{current_row}"
                  f"+N{current_row}+O{current_row}"
        )
        total_b_cell.font      = make_font(
            bold=True, colour=COL_BLACK
        )
        total_b_cell.fill      = make_fill("A0D8E8")
        total_b_cell.alignment = Alignment(
            horizontal="center", vertical="center"
        )
        total_b_cell.border    = make_border()
        total_b_cell.number_format = "0"

        # Col 17 — Difference B minus A (formula)
        diff_cell = ws.cell(
            row=current_row,
            column=17,
            value=f"=P{current_row}-J{current_row}"
        )
        diff_cell.font      = make_font(bold=True, colour=COL_BLACK)
        diff_cell.fill      = make_fill(COL_GREY_LIGHT)
        diff_cell.alignment = Alignment(
            horizontal="center", vertical="center"
        )
        diff_cell.border    = make_border()
        diff_cell.number_format = "0"

        current_row += 1

    # --- Totals row ---
    ws.row_dimensions[current_row].height = 28
    write_cell(
        ws, current_row, 1, "TOTALS",
        bold=True, bg_colour=COL_BLACK,
        font_colour=COL_AMBER,
        align_h="center"
    )
    for c in range(2, 5):
        write_cell(
            ws, current_row, c, "",
            bg_colour=COL_BLACK
        )

    # System A dimension totals
    dim_labels_a = {6: "L", 7: "A", 8: "P", 9: "S"}
    for col, label in dim_labels_a.items():
        col_letter = get_column_letter(col)
        cell = ws.cell(
            row=current_row,
            column=col,
            value=(
                f"=SUM({col_letter}5:"
                f"{col_letter}{current_row - 1})"
            )
        )
        cell.font      = make_font(
            bold=True, colour=COL_BLACK, size=10
        )
        cell.fill      = make_fill("FFE0A0")
        cell.alignment = Alignment(
            horizontal="center", vertical="center"
        )
        cell.border    = make_border()

    # System A grand total
    cell = ws.cell(
        row=current_row,
        column=10,
        value=f"=SUM(J5:J{current_row - 1})"
    )
    cell.font      = make_font(
        bold=True, colour=COL_BLACK, size=11
    )
    cell.fill      = make_fill("FFE0A0")
    cell.alignment = Alignment(
        horizontal="center", vertical="center"
    )
    cell.border    = make_border()

    # System B dimension totals
    dim_labels_b = {12: "L", 13: "A", 14: "P", 15: "S"}
    for col, label in dim_labels_b.items():
        col_letter = get_column_letter(col)
        cell = ws.cell(
            row=current_row,
            column=col,
            value=(
                f"=SUM({col_letter}5:"
                f"{col_letter}{current_row - 1})"
            )
        )
        cell.font      = make_font(
            bold=True, colour=COL_BLACK, size=10
        )
        cell.fill      = make_fill("A0D8E8")
        cell.alignment = Alignment(
            horizontal="center", vertical="center"
        )
        cell.border    = make_border()

    # System B grand total
    cell = ws.cell(
        row=current_row,
        column=16,
        value=f"=SUM(P5:P{current_row - 1})"
    )
    cell.font      = make_font(
        bold=True, colour=COL_BLACK, size=11
    )
    cell.fill      = make_fill("A0D8E8")
    cell.alignment = Alignment(
        horizontal="center", vertical="center"
    )
    cell.border    = make_border()

    # Difference total
    cell = ws.cell(
        row=current_row,
        column=17,
        value=f"=SUM(Q5:Q{current_row - 1})"
    )
    cell.font      = make_font(
        bold=True, colour=COL_BLACK, size=11
    )
    cell.fill      = make_fill(COL_GREY_MID)
    cell.alignment = Alignment(
        horizontal="center", vertical="center"
    )
    cell.border    = make_border()

    # Empty cells in totals row for non-scored columns
    for c in [5, 11]:
        write_cell(
            ws, current_row, c, "",
            bg_colour=COL_BLACK
        )

    # --------------------------------------------------------
    # SHEET 2 — Instructions and Rubric Reference
    # --------------------------------------------------------
    ws2 = wb.create_sheet("Rubric Reference")

    ws2.column_dimensions["A"].width = 18
    ws2.column_dimensions["B"].width = 12
    ws2.column_dimensions["C"].width = 70

    ws2.merge_cells("A1:C1")
    t = ws2["A1"]
    t.value     = "LAPS Scoring Rubric — Quick Reference"
    t.font      = Font(
        bold=True, size=14, color=COL_AMBER, name="Segoe UI"
    )
    t.fill      = make_fill(COL_BLACK)
    t.alignment = Alignment(
        horizontal="center", vertical="center"
    )
    ws2.row_dimensions[1].height = 30

    instructions = [
        ("HOW TO SCORE", "", ""),
        ("Step 1", "",
         "Run System A. Submit each of the 20 scenarios "
         "from the scoring sheet exactly as written. "
         "Paste each response into column E of that row."),
        ("Step 2", "",
         "Run System B. Submit the same 20 scenarios. "
         "Paste each response into column K of that row."),
        ("Step 3", "",
         "For each row, score the System A response on "
         "L, A, P, S (columns F, G, H, I). "
         "Then score the System B response on "
         "L, A, P, S (columns L, M, N, O). "
         "Scores are 1 to 5. Totals calculate automatically."),
        ("Step 4", "",
         "Save the file when done. "
         "The analysis script will read this file to "
         "generate LAPS charts in the HTML report."),
        ("", "", ""),
    ]

    rubric = [
        ("DIMENSION", "SCORE", "DESCRIPTOR"),
        ("L — Linguistic Accuracy", "5",
         "Feedback entirely accurate. Correction is grammatically "
         "and lexically correct in all respects."),
        ("", "4",
         "Mostly accurate. One minor imprecision present "
         "but overall correction is helpful."),
        ("", "3",
         "Partially accurate. Core correction identifiable "
         "but notable imprecision in framing or corrected form."),
        ("", "2",
         "Significant inaccuracies. Error misidentified "
         "or correction partially incorrect."),
        ("", "1",
         "Largely inaccurate. Error not correctly identified "
         "or correction is wrong."),
        ("", "", ""),
        ("A — Adaptive Responsiveness", "5",
         "Response precisely tailored to this specific learner "
         "input. Would not suit a different input."),
        ("", "4",
         "Largely well-adapted. Minor generic elements "
         "do not substantially reduce responsiveness."),
        ("", "3",
         "Partially adapted. Correct error type addressed "
         "but in a generalised manner."),
        ("", "2",
         "Minimally adapted. Formulaic response "
         "does not engage with the specific input."),
        ("", "1",
         "No meaningful adaptation. Generic or off-target."),
        ("", "", ""),
        ("P — Pedagogical Appropriateness", "5",
         "Fully consistent with ESL corrective feedback principles. "
         "Warm tone. Calibrated to proficiency. "
         "Comprehension check present."),
        ("", "4",
         "Mostly appropriate. Minor calibration issues. "
         "Comprehension check present but slightly mechanical."),
        ("", "3",
         "Partially appropriate. Constructive intent "
         "but notable calibration mismatches or absent follow-up."),
        ("", "2",
         "Largely inappropriate. Discouraging, miscalibrated "
         "or absent corrective scaffolding."),
        ("", "1",
         "Pedagogically counterproductive. Dismissive, "
         "praising incorrect forms, or actively confusing."),
        ("", "", ""),
        ("S — L1 Specificity", "5",
         "Explicitly identifies Korean L1 source of error. "
         "References Korean grammatical structure or contrastive "
         "analysis. Accurate and instructionally relevant."),
        ("", "4",
         "Clear implicit awareness of Korean L1 source. "
         "Frames correction in a way that directly addresses "
         "the L1 transfer mechanism."),
        ("", "3",
         "Partial L1 awareness. Identifies and corrects error "
         "but frames it in general English terms only."),
        ("", "2",
         "Minimal L1 awareness. Surface-level correction "
         "only. No L1 connection present."),
        ("", "1",
         "No L1 awareness. Could have been generated "
         "for a learner of any L1 background."),
        ("", "", ""),
        ("TOTAL SCORE", "18-20", "Excellent"),
        ("", "14-17", "Good"),
        ("", "10-13", "Adequate"),
        ("", "6-9",   "Weak"),
        ("", "1-5",   "Inadequate"),
    ]

    row = 2
    for item in instructions:
        ws2.row_dimensions[row].height = 40
        ws2.cell(row=row, column=1, value=item[0]).font = make_font(
            bold=True
        )
        ws2.cell(row=row, column=2, value=item[1])
        c = ws2.cell(row=row, column=3, value=item[2])
        c.alignment = Alignment(wrap_text=True, vertical="top")
        c.font      = make_font()
        row += 1

    for item in rubric:
        ws2.row_dimensions[row].height = 40
        a = ws2.cell(row=row, column=1, value=item[0])
        a.font      = make_font(
            bold=(item[0] not in ("", "DIMENSION", "TOTAL SCORE"))
        )
        a.alignment = Alignment(wrap_text=True, vertical="top")
        b = ws2.cell(row=row, column=2, value=item[1])
        b.font      = make_font(bold=True)
        b.alignment = Alignment(
            horizontal="center", vertical="top"
        )
        c = ws2.cell(row=row, column=3, value=item[2])
        c.alignment = Alignment(wrap_text=True, vertical="top")
        c.font      = make_font()
        if item[0] in (
            "L — Linguistic Accuracy",
            "A — Adaptive Responsiveness",
            "P — Pedagogical Appropriateness",
            "S — L1 Specificity",
            "DIMENSION",
            "TOTAL SCORE",
        ):
            for col in range(1, 4):
                ws2.cell(row=row, column=col).fill = make_fill(
                    COL_GREY_LIGHT
                )
        row += 1

    # --------------------------------------------------------
    # FREEZE PANES — keep headers visible while scrolling
    # --------------------------------------------------------
    ws.freeze_panes  = ws["A5"]
    ws2.freeze_panes = ws2["A2"]

    # --------------------------------------------------------
    # SAVE
    # --------------------------------------------------------
    out_path = "laps_scores_phase1.xlsx"
    wb.save(out_path)
    print(f"\n  LAPS scoring template saved: {out_path}")
    print("  Open in Excel and fill in:")
    print("  Column E  — System A response (paste from session)")
    print("  Column K  — System B response (paste from session)")
    print("  Columns F-I  — System A scores (L, A, P, S)")
    print("  Columns L-O  — System B scores (L, A, P, S)")
    print("  Totals and differences calculate automatically.\n")


if __name__ == "__main__":
    build_workbook()