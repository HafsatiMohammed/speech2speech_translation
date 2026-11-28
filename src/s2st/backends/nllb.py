"""Translator backend: NLLB-200 (facebook/nllb-200-*) through Transformers.

One checkpoint translates between any two of its 202 FLORES-200 languages.
The source language is a token the tokenizer prepends (`src_lang`); the
target is forced as the first generated token (`forced_bos_token_id`).
The model is a constructor parameter: distilled-600M (default), distilled-1.3B,
1.3B and 3.3B are all called the same way.

Language codes: the pipeline sends ISO 639-1 where one exists, ISO 639-3
otherwise. ISO_TO_FLORES maps a two-letter code to the FLORES code of the
variety NLLB treats as standard (ar -> arb_Arab, Modern Standard Arabic;
zh -> zho_Hans). A three-letter code goes straight to the FLORES code with
that prefix (ary -> ary_Arab, Moroccan Arabic in Arabic script, the only
script NLLB has for it). A full FLORES code (zho_Hant) is also accepted.
Codes the loaded tokenizer does not know are dropped at load time, so the
supported set is always the checkpoint's own.

Quirks absorbed here:
- The checkpoint's generation_config asks for beam search (num_beams 4) and a
  max_length of 200; decoding here is greedy and max_new_tokens scales with
  the input (GREEDY, token_budget).
- Japanese and Chinese come out word-segmented ("他 の 専門家 たち"), as in
  NLLB's training data. Spaces between two CJK characters are removed for
  those targets (`join_cjk`); spaces next to Latin text or digits stay.
- NLLB was trained on segments of at most 512 tokens: longer input is refused
  (ValueError), never truncated.
- facebook/nllb-200-* are CC-BY-NC-4.0 (non-commercial).
"""

from __future__ import annotations

import re

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from s2st.backends._mt import (
    GREEDY,
    check_input_length,
    describe_codes,
    empty_translation,
    is_blank,
    normalize_code,
    pick_device,
    pick_dtype,
    token_budget,
    unsupported_pair,
    warn_if_truncated,
)
from s2st.registry import register
from s2st.types import Translation

NAME = "nllb"

ISO_TO_FLORES = {
    "af": "afr_Latn", "ak": "aka_Latn", "am": "amh_Ethi", "ar": "arb_Arab", "as": "asm_Beng",
    "ay": "ayr_Latn", "az": "azj_Latn", "ba": "bak_Cyrl", "be": "bel_Cyrl", "bg": "bul_Cyrl",
    "bm": "bam_Latn", "bn": "ben_Beng", "bo": "bod_Tibt", "bs": "bos_Latn", "ca": "cat_Latn",
    "cs": "ces_Latn", "cy": "cym_Latn", "da": "dan_Latn", "de": "deu_Latn", "dz": "dzo_Tibt",
    "ee": "ewe_Latn", "el": "ell_Grek", "en": "eng_Latn", "eo": "epo_Latn", "es": "spa_Latn",
    "et": "est_Latn", "eu": "eus_Latn", "fa": "pes_Arab", "ff": "fuv_Latn", "fi": "fin_Latn",
    "fj": "fij_Latn", "fo": "fao_Latn", "fr": "fra_Latn", "ga": "gle_Latn", "gd": "gla_Latn",
    "gl": "glg_Latn", "gn": "grn_Latn", "gu": "guj_Gujr", "ha": "hau_Latn", "he": "heb_Hebr",
    "hi": "hin_Deva", "hr": "hrv_Latn", "ht": "hat_Latn", "hu": "hun_Latn", "hy": "hye_Armn",
    "id": "ind_Latn", "ig": "ibo_Latn", "is": "isl_Latn", "it": "ita_Latn", "ja": "jpn_Jpan",
    "jv": "jav_Latn", "ka": "kat_Geor", "kg": "kon_Latn", "ki": "kik_Latn", "kk": "kaz_Cyrl",
    "km": "khm_Khmr", "kn": "kan_Knda", "ko": "kor_Hang", "kr": "knc_Latn", "ks": "kas_Arab",
    "ku": "kmr_Latn", "ky": "kir_Cyrl", "lb": "ltz_Latn", "lg": "lug_Latn", "li": "lim_Latn",
    "ln": "lin_Latn", "lo": "lao_Laoo", "lt": "lit_Latn", "lv": "lvs_Latn", "mg": "plt_Latn",
    "mi": "mri_Latn", "mk": "mkd_Cyrl", "ml": "mal_Mlym", "mn": "khk_Cyrl", "mr": "mar_Deva",
    "ms": "zsm_Latn", "mt": "mlt_Latn", "my": "mya_Mymr", "nb": "nob_Latn", "ne": "npi_Deva",
    "nl": "nld_Latn", "nn": "nno_Latn", "no": "nob_Latn", "ny": "nya_Latn", "oc": "oci_Latn",
    "om": "gaz_Latn", "or": "ory_Orya", "pa": "pan_Guru", "pl": "pol_Latn", "ps": "pbt_Arab",
    "pt": "por_Latn", "qu": "quy_Latn", "rn": "run_Latn", "ro": "ron_Latn", "ru": "rus_Cyrl",
    "rw": "kin_Latn", "sa": "san_Deva", "sc": "srd_Latn", "sd": "snd_Arab", "sg": "sag_Latn",
    "si": "sin_Sinh", "sk": "slk_Latn", "sl": "slv_Latn", "sm": "smo_Latn", "sn": "sna_Latn",
    "so": "som_Latn", "sq": "als_Latn", "sr": "srp_Cyrl", "ss": "ssw_Latn", "st": "sot_Latn",
    "su": "sun_Latn", "sv": "swe_Latn", "sw": "swh_Latn", "ta": "tam_Taml", "te": "tel_Telu",
    "tg": "tgk_Cyrl", "th": "tha_Thai", "ti": "tir_Ethi", "tk": "tuk_Latn", "tl": "tgl_Latn",
    "tn": "tsn_Latn", "tr": "tur_Latn", "ts": "tso_Latn", "tt": "tat_Cyrl", "tw": "twi_Latn",
    "ug": "uig_Arab", "uk": "ukr_Cyrl", "ur": "urd_Arab", "uz": "uzn_Latn", "vi": "vie_Latn",
    "wo": "wol_Latn", "xh": "xho_Latn", "yi": "ydd_Hebr", "yo": "yor_Latn", "zh": "zho_Hans",
    "zu": "zul_Latn",
}  # fmt: skip
"""ISO 639-1 -> FLORES-200. Macrolanguages map to the variety NLLB uses as standard."""

MACRO_ISO3 = {
    "ara": "arb_Arab", "zho": "zho_Hans", "fas": "pes_Arab", "msa": "zsm_Latn",
    "lav": "lvs_Latn", "swa": "swh_Latn", "uzb": "uzn_Latn", "mon": "khk_Cyrl",
    "nep": "npi_Deva", "ori": "ory_Orya", "pus": "pbt_Arab", "sqi": "als_Latn",
    "aze": "azj_Latn", "kur": "kmr_Latn", "que": "quy_Latn", "mlg": "plt_Latn",
    "orm": "gaz_Latn", "yid": "ydd_Hebr", "nor": "nob_Latn", "kau": "knc_Latn",
    "ful": "fuv_Latn", "aym": "ayr_Latn", "est": "est_Latn",
}  # fmt: skip
"""ISO 639-3 macrolanguage codes, which are not FLORES prefixes themselves."""

SCRIPT_DEFAULT = {
    "arb": "arb_Arab", "zho": "zho_Hans", "kas": "kas_Arab", "ace": "ace_Latn",
    "bjn": "bjn_Latn", "min": "min_Latn", "taq": "taq_Latn", "knc": "knc_Latn",
}  # fmt: skip
"""ISO 639-3 codes NLLB has in two scripts: the script used when the code alone is given."""

_FLORES = re.compile(r"^[a-z]{3}_[A-Z][a-z]{3}$")
_CJK = r"\u3000-\u303f\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uff00-\uffef"
_CJK_GAP = re.compile(rf"(?<=[{_CJK}])\s+(?=[{_CJK}])")
UNSPACED_SCRIPTS = ("_Jpan", "_Hans", "_Hant")
"""Targets written without spaces between words."""


def join_cjk(text: str) -> str:
    """Remove whitespace between two CJK characters (kana, kanji, CJK punctuation)."""
    return _CJK_GAP.sub("", text)


def flores_codes(known: set[str]) -> dict[str, str]:
    """Every code the pipeline may send -> FLORES code, restricted to `known`."""
    mapping: dict[str, str] = {}
    by_prefix: dict[str, list[str]] = {}
    for code in sorted(known):
        by_prefix.setdefault(code[:3], []).append(code)
    for iso3, codes in by_prefix.items():
        mapping[iso3] = SCRIPT_DEFAULT.get(iso3, codes[0]) if len(codes) > 1 else codes[0]
    for table in (MACRO_ISO3, ISO_TO_FLORES):
        mapping.update({k: v for k, v in table.items() if v in known})
    mapping = {k: v for k, v in mapping.items() if v in known}
    mapping.update({code: code for code in known})
    return mapping


def resolve(language: str, mapping: dict[str, str]) -> str | None:
    if _FLORES.match(language.strip()):
        return mapping.get(language.strip())
    return mapping.get(normalize_code(language))


@register("translator", NAME)
class NLLBTranslator:
    def __init__(
        self,
        model: str = "facebook/nllb-200-distilled-600M",
        revision: str | None = None,
        device: str = "mps",
        dtype: str = "float32",
        max_new_tokens: int = 512,
        new_tokens_per_input_token: float = 3.0,
        new_tokens_margin: int = 16,
        max_input_tokens: int = 512,
        join_cjk: bool = True,
    ) -> None:
        """
        model: any facebook/nllb-200-* checkpoint (distilled-600M, distilled-1.3B, 1.3B, 3.3B).
        dtype: torch dtype name. float32 by default (the reference precision; the
            600M model is 2.5 GB in it). "float16" halves memory for 1.3B / 3.3B.
        max_new_tokens: the cap. The budget per call is
            new_tokens_per_input_token * input tokens + new_tokens_margin, capped here.
        max_input_tokens: longer input raises ValueError instead of being truncated.
        join_cjk: remove the spaces NLLB puts between Japanese / Chinese words.
        """
        self._device = pick_device(device)
        self._tokenizer = AutoTokenizer.from_pretrained(model, revision=revision)
        loaded = AutoModelForSeq2SeqLM.from_pretrained(
            model, revision=revision, dtype=pick_dtype(dtype)
        )
        self._model = loaded.to(self._device).eval()
        unk = self._tokenizer.unk_token_id
        candidates = {*ISO_TO_FLORES.values(), *MACRO_ISO3.values(), *self._special_codes()}
        known = {c for c in candidates if self._tokenizer.convert_tokens_to_ids(c) != unk}
        self._codes = flores_codes(known)
        self._cap = max_new_tokens
        self._ratio = new_tokens_per_input_token
        self._margin = new_tokens_margin
        self._max_input = max_input_tokens
        self._join_cjk = join_cjk

    def _special_codes(self) -> set[str]:
        tokens = getattr(self._tokenizer, "additional_special_tokens", None) or []
        tokens = [*tokens, *getattr(self._tokenizer, "get_vocab", dict)().keys()]
        return {t for t in tokens if isinstance(t, str) and _FLORES.match(t)}

    @property
    def languages(self) -> list[str]:
        """The FLORES codes this checkpoint knows."""
        return sorted(set(self._codes.values()))

    def translate(self, text: str, source_language: str, target_language: str) -> Translation:
        src = resolve(source_language, self._codes)
        tgt = resolve(target_language, self._codes)
        if src is None or tgt is None:
            raise unsupported_pair(
                NAME, source_language, target_language,
                "ISO 639-1/639-3 or FLORES-200 codes of " + describe_codes(self.languages),
            )  # fmt: skip
        if is_blank(text):
            return empty_translation(source_language, target_language)

        self._tokenizer.src_lang = src
        inputs = self._tokenizer(text.strip(), return_tensors="pt")
        n_tokens = int(inputs["input_ids"].shape[-1])
        check_input_length(NAME, n_tokens, self._max_input)
        inputs = {k: v.to(self._device) for k, v in inputs.items()}
        budget = token_budget(n_tokens, self._ratio, self._margin, self._cap)
        with torch.inference_mode():
            output_ids = self._model.generate(
                **inputs,
                forced_bos_token_id=self._tokenizer.convert_tokens_to_ids(tgt),
                max_new_tokens=budget,
                **GREEDY,
            )
        # The first position is the decoder start token, not generated.
        warn_if_truncated(NAME, int(output_ids.shape[-1]) - 1, budget)
        out = self._tokenizer.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
        if self._join_cjk and tgt.endswith(UNSPACED_SCRIPTS):
            out = join_cjk(out)
        return Translation(out, source_language, target_language)
