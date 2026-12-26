import functools
import pandas as pd
from collections import defaultdict, Counter
import re
from typing import Tuple, List, Dict, Set
import difflib
import logging

logger = logging.getLogger(__name__)

_CONTEXT_TITLE_PATTERNS = {
    "electrical": tuple(
        re.compile(pattern, re.IGNORECASE)
        for pattern in (
            r"electrical\s+plan",
            r"power\s+plan",
            r"lighting\s+plan",
            r"fire\s+alarm",
            r"electrical\s+room",
            r"(?:power\s+&\s*electrical|electrical\s+&\s*power)",
            r"(?:power\s+and\s+electrical|electrical\s+and\s+power)\b",
        )
    ),
    "mechanical": tuple(
        re.compile(pattern, re.IGNORECASE)
        for pattern in (
            r"hvac\s+plan",
            r"mechanical\s+plan",
            r"plumbing\s+plan",
            r"piping\s+plan",
            r"\berv[-\s]?\d*",
            r"\bhrv[-\s]?\d*",
            r"\bahu[-\s]?\d*",
            r"\brtu[-\s]?\d*",
            r"\bfcu[-\s]?\d*",
            r"\bvav[-\s]?\d*",
            r"\bcav[-\s]?\d*",
        )
    ),
    "architectural": tuple(
        re.compile(pattern, re.IGNORECASE)
        for pattern in (
            r"floor\s+plan",
            r"architectural\s+plan",
            r"site\s+plan",
            r"elevation",
        )
    ),
    "structural": tuple(
        re.compile(pattern, re.IGNORECASE)
        for pattern in (
            r"structural\s+plan",
            r"framing\s+plan",
            r"foundation\s+plan",
            r"structural\s+steel",
            r"concrete\s+slab",
            r"steel\s+framing",
            r"reinforcing\s+plan",
            r"retaining\s+wall",
            r"lintel",
            r"\br\.?\s*c\.?\b",
            r"reinforced\s+concrete",
        )
    ),
    "site": tuple(
        re.compile(pattern, re.IGNORECASE)
        for pattern in (
            r"plot\s+plan",
            r"site\s+plan",
            r"plan\s+c[-\s]?\d+",
            r"grading\s+plan",
            r"landscape\s+plan",
            r"paving\s+plan",
            r"site\s+services",
            r"site\s+survey",
            r"civil\s+plan",
        )
    ),
}
_ARCH_DIMENSION_PATTERN = re.compile(
    r'\d+["\'][\-\s]*\d+["\']|\d+\'\s*\d+"|\d+mm|\d+cm',
    re.IGNORECASE,
)
_ELECTRICAL_CONTEXT_PATTERN = re.compile(
    r"panel\s+[A-Z]+|\d+A|\d+V|\d+W|circuit",
    re.IGNORECASE,
)
_MECHANICAL_CONTEXT_PATTERN = re.compile(
    r"cfm|btu|ahu-\d+|rtu-\d+|vav|fcu",
    re.IGNORECASE,
)
_OCR_FALSE_POSITIVE_PATTERNS = tuple(
    re.compile(pattern)
    for pattern in (
        r"(\w)\1{2,}",
        r"[il]ections$",
        r"ding$",
        r"^connecti",
        r"^stora",
    )
)
_WORD_PATTERN = re.compile(r"\b\w+\b")


@functools.lru_cache(maxsize=32)
def _cached_extract_drawing_context(text: str) -> Dict[str, int]:
    """
    Pure function: extract context scores from text.
    Cached so identical text (same OCR / priority / SD) is processed only once
    across all get_classification_confidence / discipline_score_counter calls.
    """
    context_scores: Dict[str, int] = {}

    for discipline, patterns in _CONTEXT_TITLE_PATTERNS.items():
        for pattern in patterns:
            if pattern.search(text):
                context_scores[discipline] = context_scores.get(discipline, 0) + 5

    if _ARCH_DIMENSION_PATTERN.search(text):
        context_scores["architectural"] = context_scores.get("architectural", 0) + 2

    if _ELECTRICAL_CONTEXT_PATTERN.search(text):
        context_scores["electrical"] = context_scores.get("electrical", 0) + 2

    if _MECHANICAL_CONTEXT_PATTERN.search(text):
        context_scores["mechanical"] = context_scores.get("mechanical", 0) + 2

    return context_scores


class DrawingClassifier:
    def __init__(self, keyword_csv_path: str):
        logger.info(
            f"Initializing DrawingClassifier with keyword CSV: {keyword_csv_path}"
        )

        try:
            self.mapping = pd.read_csv(keyword_csv_path)
            logger.info(f"Successfully loaded {len(self.mapping)} keywords from CSV")
        except Exception as e:
            logger.error(f"Failed to load keyword CSV: {e}")
            raise

        self.mapping["KEYWORD"] = self.mapping["KEYWORD"].str.lower().str.strip()
        self.mapping["DISCIPLINE"] = self.mapping["DISCIPLINE"].str.strip()
        self.mapping["SUB_DISCIPLINE"] = self.mapping["SUB_DISCIPLINE"].str.strip()

        # Create discipline hierarchy for better scoring
        self.discipline_hierarchy = self._build_discipline_hierarchy()
        logger.info(
            f"Built discipline hierarchy with {len(self.discipline_hierarchy)} disciplines"
        )

        # Build keyword variations for better matching
        self.keyword_variations = self._build_keyword_variations()
        logger.info(
            f"Built keyword variations for {len(self.keyword_variations)} keywords"
        )
        self.keyword_regex_patterns = {
            keyword: re.compile(keyword.replace(" ", r"\s+"))
            for keyword in self.mapping["KEYWORD"]
            if " " in keyword
        }
        self.keyword_score_patterns = self._build_keyword_score_patterns()
        logger.info(
            f"Built {len(self.keyword_score_patterns)} keyword scoring regex patterns"
        )

        # Build sets for improved fuzzy matching
        self.common_words = self._build_common_words_set()
        self.keyword_stems = self._build_keyword_stems()

    def _build_discipline_hierarchy(self) -> Dict[str, List[str]]:
        """Build a hierarchy of disciplines and their sub-disciplines"""
        logger.info("Building discipline hierarchy")
        hierarchy = defaultdict(list)

        for _, row in self.mapping.iterrows():
            discipline = row["DISCIPLINE"]
            sub_discipline = row["SUB_DISCIPLINE"]
            if sub_discipline not in hierarchy[discipline]:
                hierarchy[discipline].append(sub_discipline)

        result = dict(hierarchy)
        logger.info(f"Discipline hierarchy created: {list(result.keys())}")
        return result

    def _build_keyword_score_patterns(self) -> List[Tuple[re.Pattern, str, int]]:
        """Precompile exact keyword scoring patterns used by confidence scoring."""
        patterns: List[Tuple[re.Pattern, str, int]] = []
        for _, row in self.mapping.iterrows():
            keyword = row["KEYWORD"]
            discipline = row["DISCIPLINE"]
            keyword_variations = self.keyword_variations.get(keyword, [keyword])
            for variant in keyword_variations:
                pattern = re.compile(
                    r"\b" + re.escape(variant) + r"(?:s|es|ing|ed)?\b",
                    re.IGNORECASE,
                )
                patterns.append((pattern, discipline, len(variant.split()) + 1))
        return patterns

    def _build_keyword_variations(self) -> Dict[str, List[str]]:
        """Build variations of keywords for better matching"""
        logger.info("Building keyword variations")
        variations = {}

        for _, row in self.mapping.iterrows():
            keyword = row["KEYWORD"]
            keyword_vars = [keyword]

            # Add plural forms
            if not keyword.endswith("s"):
                keyword_vars.append(keyword + "s")
            if keyword.endswith("y"):
                keyword_vars.append(keyword[:-1] + "ies")

            # Add common abbreviations and variations
            abbrev_map = {
                "heating ventilation air conditioning": ["hvac", "h.v.a.c", "vac"],
                "air conditioning": ["ac", "a/c", "aircon"],
                "electrical": ["elec", "elect"],
                "mechanical": ["mech"],
                "architectural": ["arch"],
                "structural": ["struct"],
                "plumbing": ["plumb"],
                "lighting": ["lights"],
                "fire alarm": ["fire", "alarm"],
                "exit light": ["exit", "emergency light"],
                "pull switches": ["pull station", "manual pull"],
                "sprinkler": ["sprinklers", "fire sprinkler"],
                "floor plan": ["plan", "layout", "floorplan"],
                "elevation": ["elev"],
                "demolition": ["demo"],
                "steel": ["structural steel"],
                "concrete": ["concrete slab", "concrete wall"],
                "oxygen": ["o2"],
                "nitrous oxide": ["n2o", "nitrous"],
                "medical air": ["med air"],
                "vacuum": ["vac", "suction"],
            }

            for full_term, abbrevs in abbrev_map.items():
                if keyword in full_term or full_term in keyword:
                    keyword_vars.extend(abbrevs)

            variations[keyword] = list(set(keyword_vars))

        logger.info(f"Created variations for {len(variations)} keywords")
        return variations

    def _build_common_words_set(self) -> Set[str]:
        """Build a set of common English words that should be excluded from fuzzy matching"""
        common_words = {
            # Common OCR confusion words
            "the",
            "and",
            "for",
            "are",
            "but",
            "not",
            "you",
            "all",
            "can",
            "had",
            "her",
            "was",
            "one",
            "our",
            "out",
            "day",
            "get",
            "has",
            "him",
            "his",
            "how",
            "man",
            "new",
            "now",
            "old",
            "see",
            "two",
            "way",
            "who",
            "boy",
            "did",
            "its",
            "let",
            "put",
            "say",
            "she",
            "too",
            "use",
            # Common document words that cause confusion
            "page",
            "line",
            "date",
            "time",
            "name",
            "number",
            "text",
            "word",
            "note",
            "item",
            "part",
            "back",
            "side",
            "left",
            "right",
            "top",
            "bottom",
            "up",
            "down",
            "over",
            "under",
            "next",
            "last",
            "first",
            "second",
            "third",
            # Numbers and measurements that appear in text
            "wide",
            "long",
            "high",
            "deep",
            "thick",
            "thin",
            "large",
            "small",
            "big",
            "little",
            # Common misspellings/OCR errors
            "lections",
            "serding",
            "connecti",
            "reflector",
            "starlite",
            "ploe",
            "ringe",
            "stora",
            "comm",
            "cale",
            "doctors",
            "monument",
            "cast",
            # Engineering drawing ubiquitous words causing fuzzy false positives:
            # drain/drainage ~ drawing/drawings/drawn, cable ~ scale,
            # planting ~ planning, projection ~ project, bollard ~ board,
            # conference ~ convenience, counters ~ computer, lighting ~ lifting,
            # lease ~ laser, services ~ devices, shell ~ shelf, demising ~ existing
            "drawing",
            "drawings",
            "drawn",
            "draw",
            "scale",
            "planning",
            "planned",
            "project",
            "projects",
            "board",
            "boards",
            "convenience",
            "stored",
            "store",
            "shelf",
            "shelves",
            "existing",
            "lifting",
            "computer",
            "computers",
            "laser",
            "devices",
            "elevator",
            "elevators",
        }
        return common_words

    def _build_keyword_stems(self) -> Dict[str, str]:
        """Build a mapping of keyword stems for better matching"""
        stems = {}
        for _, row in self.mapping.iterrows():
            keyword = row["KEYWORD"]
            # Simple stemming - remove common suffixes
            stem = keyword
            if stem.endswith("ing"):
                stem = stem[:-3]
            elif stem.endswith("ed"):
                stem = stem[:-2]
            elif stem.endswith("s") and len(stem) > 3:
                stem = stem[:-1]
            stems[stem] = keyword
        return stems

    def _clean_and_normalize_text(self, text: str) -> str:
        """Enhanced text cleaning to remove addresses, emails, dates, and other noise"""
        if not text or not text.strip():
            return ""

        # Convert to lowercase for processing
        text = text.lower()

        # Remove email addresses
        text = re.sub(r"\b[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}\b", "", text)

        # Remove phone numbers (various formats)
        text = re.sub(
            r"\b(?:\+?1[-.\s]?)?\(?[0-9]{3}\)?[-.\s]?[0-9]{3}[-.\s]?[0-9]{4}\b",
            "",
            text,
        )
        text = re.sub(r"\b[0-9]{3}[-.\s][0-9]{3}[-.\s][0-9]{4}\b", "", text)

        # Remove dates (various formats)
        date_patterns = [
            r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2,4}\b",  # MM/DD/YYYY, MM-DD-YYYY
            r"\b\d{2,4}[/-]\d{1,2}[/-]\d{1,2}\b",  # YYYY/MM/DD, YYYY-MM-DD
            r"\b\d{1,2}\s+(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*\s+\d{2,4}\b",  # DD Month YYYY
            r"\b(jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)\w*\s+\d{1,2},?\s+\d{2,4}\b",  # Month DD, YYYY
            r"\b\d{1,2}[/-]\d{1,2}[/-]\d{2}\b",  # MM/DD/YY
        ]
        for pattern in date_patterns:
            text = re.sub(pattern, "", text, flags=re.IGNORECASE)

        # Remove postal codes (Canadian and US formats)
        text = re.sub(
            r"\b[a-z]\d[a-z]\s?\d[a-z]\d\b", "", text
        )  # Canadian postal codes
        text = re.sub(r"\b\d{5}(?:-\d{4})?\b", "", text)  # US ZIP codes

        # Remove page references
        text = re.sub(r"\bpage\s+\d+\s+of\s+\d+\b", "", text, flags=re.IGNORECASE)

        # Remove common company/organization suffixes
        text = re.sub(
            r"\b(?:inc|ltd|llc|corp|corporation|company|co||authority)\b[.,]?",
            "",
            text,
            flags=re.IGNORECASE,
        )

        # Remove geographic locations (provinces, states, countries)
        locations = r"\b(?:ns|nb|bc|ab|sk|mb|on|qc|pe|nl|yk|nt|nu|nova\s+scotia|new\s+brunswick|british\s+columbia|alberta|saskatchewan|manitoba|ontario|quebec|prince\s+edward\s+island|newfoundland|yukon|northwest\s+territories|nunavut|canada|usa|united\s+states)\b"
        text = re.sub(locations, "", text, flags=re.IGNORECASE)

        # Remove standalone numbers (likely IDs, codes, etc.)
        text = re.sub(r"\b\d{5,}\b", "", text)  # Remove long number sequences

        # Remove special characters but keep some technical ones
        text = re.sub(r"[^\w\s\-:.'\"()/_]", " ", text)

        # Normalize whitespace
        text = re.sub(r"\s{2,}", " ", text).strip()

        return text

    def _extract_drawing_context(self, text: str) -> Dict[str, int]:
        """Extract contextual clues from drawing text (result cached per unique text)."""
        logger.info("Extracting drawing context from text")
        result = _cached_extract_drawing_context(text)
        logger.info(f"Context extraction complete. Scores: {result}")
        return defaultdict(int, result)

    def _is_valid_fuzzy_match(self, keyword: str, word: str, similarity: float) -> bool:
        """Enhanced validation for fuzzy matches to reduce false positives"""

        # Skip if word is in common words list
        if word.lower() in self.common_words:
            logger.debug(f"Skipping common word: {word}")
            return False

        # Length difference threshold - reject if too different in length
        length_ratio = min(len(keyword), len(word)) / max(len(keyword), len(word))
        if (
            length_ratio < 0.6
        ):  # Reject if one word is less than 60% the length of the other
            logger.debug(
                f"Length difference too large: {keyword} vs {word} (ratio: {length_ratio:.2f})"
            )
            return False

        # Character composition check - ensure they share enough common characters
        keyword_chars = set(keyword.lower())
        word_chars = set(word.lower())
        char_overlap = len(keyword_chars & word_chars) / len(keyword_chars | word_chars)
        if char_overlap < 0.5:  # At least 50% character overlap
            logger.debug(
                f"Insufficient character overlap: {keyword} vs {word} (overlap: {char_overlap:.2f})"
            )
            return False

        # Enhanced similarity check based on word length
        min_similarity = (
            0.85 if len(keyword) <= 4 else 0.8 if len(keyword) <= 6 else 0.75
        )
        if similarity < min_similarity:
            logger.debug(
                f"Similarity too low: {keyword} vs {word} (similarity: {similarity:.2f}, required: {min_similarity:.2f})"
            )
            return False

        # Check for common OCR error patterns that should be rejected
        word_lower = word.lower()
        for pattern in _OCR_FALSE_POSITIVE_PATTERNS:
            if pattern.search(word_lower):
                logger.debug(
                    f"OCR error pattern detected: {word} matches {pattern.pattern}"
                )
                return False

        # Contextual validation - prefer technical terms over common words
        technical_indicators = [
            "plan",
            "system",
            "control",
            "switch",
            "panel",
            "valve",
            "pump",
            "motor",
        ]
        is_technical_keyword = any(
            indicator in keyword.lower() for indicator in technical_indicators
        )
        is_technical_word = any(
            indicator in word.lower() for indicator in technical_indicators
        )

        if is_technical_keyword and not is_technical_word:
            # Technical keyword matched to non-technical word - be more strict
            if similarity < 0.9:
                logger.debug(
                    f"Technical keyword matched to non-technical word with low similarity: {keyword} vs {word}"
                )
                return False

        return True

    def _fuzzy_match_keywords(
        self, text: str, threshold: float = 0.75
    ) -> List[Tuple[str, float]]:
        """Find keywords using improved fuzzy matching with better validation"""
        logger.info(f"Starting fuzzy keyword matching with threshold {threshold}")
        text_lower = text.lower()
        text_words = _WORD_PATTERN.findall(text_lower)
        matched_keywords = []

        for _, row in self.mapping.iterrows():
            keyword = row["KEYWORD"]

            # Exact match first (highest priority)
            if keyword in text_lower:
                matched_keywords.append((keyword, 1.0))
                logger.debug(f"Exact fuzzy match: {keyword} (score: 1.0)")
                continue

            # Multi-word keyword matching
            if " " in keyword:
                keyword_pattern = self.keyword_regex_patterns.get(keyword)
                if keyword_pattern and keyword_pattern.search(text_lower):
                    matched_keywords.append((keyword, 0.95))
                    logger.debug(f"Multi-word fuzzy match: {keyword} (score: 0.95)")
                    continue

            # Single word fuzzy matching with enhanced validation
            best_match = None
            best_similarity = 0

            for word in text_words:
                if len(word) > 2:  # Skip very short words
                    similarity = difflib.SequenceMatcher(None, keyword, word).ratio()

                    if similarity >= threshold and similarity > best_similarity:
                        if self._is_valid_fuzzy_match(keyword, word, similarity):
                            best_match = word
                            best_similarity = similarity

            if best_match:
                matched_keywords.append((keyword, best_similarity))
                logger.debug(
                    f"Valid fuzzy match: {keyword} ~ {best_match} (score: {best_similarity:.2f})"
                )

        logger.info(f"Fuzzy matching complete. Found {len(matched_keywords)} matches")
        return matched_keywords

    def classify(self, text: str) -> Tuple[str, str]:
        """Classify drawing text with improved logic"""
        logger.info("Starting drawing classification")

        if not text or not text.strip():
            logger.warning("Empty or whitespace-only text provided")
            return "Unknown", "Unknown"

        logger.info(f"Input text length: {len(text)} characters")

        # # Clean and normalize text
        # text = re.sub(r"[^\w\s\-:.'\"()/_]", " ", text.lower())
        # text = re.sub(r"\s{2,}", " ", text).strip()
        # logger.info(f"Cleaned text length: {len(text)} characters")

        # Enhanced cleaning and normalization
        text = self._clean_and_normalize_text(text)

        if not text:  # Check if text is empty after cleaning
            logger.warning("Text is empty after cleaning")
            return "Unknown", "Unknown"

        logger.info(f"Cleaned Text: {text}")

        # Initialize scoring
        discipline_scores = Counter()
        sub_discipline_scores = defaultdict(Counter)
        matched_keywords = set()

        # Track keyword matches for each discipline and sub-discipline
        # keyword_matches = defaultdict(lambda: defaultdict(list))

        keyword_matches = defaultdict(
            lambda: defaultdict(
                lambda: defaultdict(
                    lambda: {"total_matches": 0, "total_score": 0, "variants": []}
                )
            )
        )

        # Get contextual scores
        context_scores = self._extract_drawing_context(text)
        for discipline, score in context_scores.items():
            discipline_scores[discipline.title()] += score
            logger.info(f"Context score added: {discipline.title()} +{score}")

        # Print context matches
        # if context_scores:
        #     print(f"\n=== CONTEXT MATCHES ===")
        #     for discipline, score in context_scores.items():
        #         print(f"{discipline.title()}: +{score} points from context patterns")

        # Exact keyword matching with variations
        logger.info("Starting exact keyword matching")

        # for _, row in self.mapping.iterrows():
        #     keyword = row["KEYWORD"]
        #     discipline = row["DISCIPLINE"]
        #     sub_discipline = row["SUB_DISCIPLINE"]

        #     # Check all keyword variations
        #     keyword_variations = self.keyword_variations.get(keyword, [keyword])

        #     for variant in keyword_variations:
        #         # Create flexible pattern for keyword matching
        #         pattern = r"\b" + re.escape(variant) + r"(?:s|es|ing|ed)?\b"

        #         matches = len(re.findall(pattern, text, re.IGNORECASE))
        #         if matches > 0:
        #             # Weight based on keyword specificity and frequency
        #             keyword_weight = (
        #                 len(variant.split()) + 1
        #             )  # Multi-word keywords get more weight
        #             score = matches * keyword_weight

        #             discipline_scores[discipline] += score
        #             sub_discipline_scores[discipline][sub_discipline] += score
        #             matched_keywords.add(keyword)

        #             # Store keyword match information
        #             match_info = f"{keyword} (variant: '{variant}', matches: {matches}, score: {score})"
        #             keyword_matches[discipline][sub_discipline].append(match_info)

        #             logger.info(
        #                 f"Keyword match: {discipline}->{sub_discipline}: {match_info}"
        #             )

        for _, row in self.mapping.iterrows():
            keyword = row["KEYWORD"]
            discipline = row["DISCIPLINE"]
            sub_discipline = row["SUB_DISCIPLINE"]
            keyword_variations = self.keyword_variations.get(keyword, [keyword])

            for variant in keyword_variations:
                pattern = r"\b" + re.escape(variant) + r"(?:s|es|ing|ed)?\b"
                matches = len(re.findall(pattern, text, re.IGNORECASE))
                if matches > 0:
                    keyword_weight = len(variant.split()) + 1
                    score = matches * keyword_weight

                    discipline_scores[discipline] += score
                    sub_discipline_scores[discipline][sub_discipline] += score
                    matched_keywords.add(keyword)

                    # --- Improved aggregation by keyword ---
                    info = keyword_matches[discipline][sub_discipline][keyword]
                    info["total_matches"] += matches
                    info["total_score"] += score
                    info["variants"].append((variant, matches, score))

        # # Improved fuzzy matching for OCR errors
        # fuzzy_matches = self._fuzzy_match_keywords(text, threshold=0.75)
        # fuzzy_matches_found = []

        # for keyword, similarity in fuzzy_matches:
        #     if keyword not in matched_keywords:  # Avoid double counting
        #         row = self.mapping[self.mapping["KEYWORD"] == keyword].iloc[0]
        #         discipline = row["DISCIPLINE"]
        #         sub_discipline = row["SUB_DISCIPLINE"]

        #         # Reduced weight for fuzzy matches, further reduced for lower similarity
        #         base_score = 2
        #         similarity_factor = similarity  # Scale by similarity
        #         score = int(base_score * similarity_factor)

        #         discipline_scores[discipline] += score
        #         sub_discipline_scores[discipline][sub_discipline] += score

        #         # Store fuzzy match information
        #         fuzzy_info = f"{keyword} (similarity: {similarity:.2f}, score: {score})"
        #         fuzzy_matches_found.append((discipline, sub_discipline, fuzzy_info))

        #         logger.info(
        #             f"Fuzzy match added: {discipline}->{sub_discipline}: {fuzzy_info}"
        #         )

        fuzzy_matches = self._fuzzy_match_keywords(text, threshold=0.75)

        fuzzy_matches_found = []
        processed_keywords = set()  # Track already processed keywords

        for keyword, similarity in fuzzy_matches:
            if keyword not in matched_keywords and keyword not in processed_keywords:
                # Get all rows for this keyword (handles duplicates)
                keyword_rows = self.mapping[self.mapping["KEYWORD"] == keyword]

                for _, row in keyword_rows.iterrows():
                    discipline = row["DISCIPLINE"]
                    sub_discipline = row["SUB_DISCIPLINE"]

                    # Reduced weight for fuzzy matches, further reduced for lower similarity
                    base_score = 2
                    similarity_factor = similarity  # Scale by similarity
                    score = int(base_score * similarity_factor)

                    discipline_scores[discipline] += score
                    sub_discipline_scores[discipline][sub_discipline] += score

                    # Store fuzzy match information
                    fuzzy_info = (
                        f"{keyword} (similarity: {similarity:.2f}, score: {score})"
                    )
                    fuzzy_matches_found.append((discipline, sub_discipline, fuzzy_info))

                    logger.debug(
                        f"Fuzzy match added: {discipline}->{sub_discipline}: {fuzzy_info}"
                    )

                processed_keywords.add(keyword)

        # # Print exact keyword matches
        # if keyword_matches:
        #     print(f"\n=== EXACT KEYWORD MATCHES ===")
        #     for discipline in sorted(keyword_matches.keys()):
        #         print(f"\n{discipline.upper()}:")
        #         for sub_discipline in sorted(keyword_matches[discipline].keys()):
        #             print(f"  {sub_discipline}:")
        #             for match in keyword_matches[discipline][sub_discipline]:
        #                 print(f"    - {match}")

        # if keyword_matches:
        #     print(f"\n=== EXACT KEYWORD MATCHES ===")
        #     for discipline in sorted(keyword_matches.keys()):
        #         print(f"\n{discipline.upper()}:")
        #         for sub_discipline in sorted(keyword_matches[discipline].keys()):
        #             print(f"  {sub_discipline}:")
        #             for keyword, info in keyword_matches[discipline][
        #                 sub_discipline
        #             ].items():
        #                 variant_details = ""
        #                 if len(info["variants"]) > 1:
        #                     # List out variants and counts, e.g.: (plan: 6, plans: 2)
        #                     variants_str = ", ".join(
        #                         [f"{v}={m}" for v, m, _ in info["variants"]]
        #                     )
        #                     variant_details = f" [by variant: {variants_str}]"
        #                 print(
        #                     f"    - {keyword}: total matches={info['total_matches']}, total score={info['total_score']}{variant_details}"
        #                 )

        # Print fuzzy matches
        # if fuzzy_matches_found:
        #     print(f"\n=== FUZZY KEYWORD MATCHES ===")
        #     for discipline, sub_discipline, fuzzy_info in fuzzy_matches_found:
        #         print(f"{discipline} -> {sub_discipline}: {fuzzy_info}")

        # # Print final scores
        # if discipline_scores:
        #     print(f"\n=== FINAL DISCIPLINE SCORES ===")
        #     logger.info("Final discipline scores calculated")
        #     for discipline, score in discipline_scores.most_common():
        #         print(f"{discipline}: {score} points")
        #         logger.info(f"Final score: {discipline} = {score} points")
        #         # Print sub-discipline breakdown
        #         if (
        #             discipline in sub_discipline_scores
        #             and sub_discipline_scores[discipline]
        #         ):
        #             print(f"  Sub-discipline breakdown:")
        #             for sub_disc, sub_score in sub_discipline_scores[
        #                 discipline
        #             ].most_common():
        #                 print(f"    {sub_disc}: {sub_score} points")
        #                 logger.info(
        #                     f"Sub-discipline score: {discipline}->{sub_disc} = {sub_score} points"
        #                 )

        # Return results
        if not discipline_scores:
            print("\nNo keywords matched - returning Unknown/Unknown")
            logger.warning("No discipline scores found - classification failed")
            return "Unknown", "Unknown"

        # Get best discipline
        best_discipline = discipline_scores.most_common(1)[0][0]
        logger.info(f"Best discipline determined: {best_discipline}")

        # Get best sub-disciplines for the winning discipline
        if best_discipline in sub_discipline_scores:
            best_subs = sub_discipline_scores[best_discipline]
            # Return top sub-disciplines (limit to avoid overly long results)
            top_subs = [sub for sub, _ in best_subs.most_common(3)]
            result_discipline = best_discipline
            result_sub_disciplines = "; ".join(top_subs)
            logger.info(f"Top sub-disciplines for {best_discipline}: {top_subs}")
        else:
            # Fallback to all sub-disciplines for this discipline
            all_subs = self.discipline_hierarchy.get(best_discipline, ["General"])
            result_discipline = best_discipline
            result_sub_disciplines = "; ".join(all_subs[:3])
            logger.info(
                f"Using fallback sub-disciplines for {best_discipline}: {all_subs[:3]}"
            )

        # Print final classification result
        # print(f"\n=== CLASSIFICATION RESULT ===")
        # print(f"Discipline: {result_discipline}")
        # print(f"Sub-disciplines: {result_sub_disciplines}")

        logger.info(
            f"Classification complete: {result_discipline} -> {result_sub_disciplines}"
        )
        return result_discipline, result_sub_disciplines

    def discipline_score_counter_for_confidence(self, text: str) -> Counter:
        """
        Raw discipline scores for the same signals as get_classification_confidence
        (title/context patterns + exact keyword matches only). Used to merge scores
        from two texts without incorrectly blending normalized percentages.
        """
        text = re.sub(r"[^\w\s\-:.'\"()/_]", " ", text.lower())
        text = re.sub(r"\s{2,}", " ", text).strip()

        discipline_scores = Counter()

        context_scores = self._extract_drawing_context(text)
        for discipline, score in context_scores.items():
            discipline_scores[discipline.title()] += score

        for pattern, discipline, weight in self.keyword_score_patterns:
            matches = len(pattern.findall(text))
            if matches > 0:
                discipline_scores[discipline] += matches * weight

        return discipline_scores

    def get_classification_confidence(self, text: str) -> Dict[str, float]:
        """Return confidence scores for all disciplines"""
        logger.info("Calculating classification confidence scores")

        discipline_scores = self.discipline_score_counter_for_confidence(text)

        total_score = sum(discipline_scores.values())
        if total_score == 0:
            logger.debug("No confidence scores calculated - no matches found")
            return {}

        confidence = {
            discipline: (score / total_score) * 100
            for discipline, score in discipline_scores.items()
        }

        logger.info(f"Confidence scores calculated: {confidence}")
        return dict(sorted(confidence.items(), key=lambda x: x[1], reverse=True))
