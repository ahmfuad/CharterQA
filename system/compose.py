"""Pillar A — compose the answer FROM RECORD FIELDS ONLY (invariant 1), each fact with its source_ref (invariant 2).

Template composition (row C1 in AGENTS.md §6.9). An optional LLM rephrase must pass `fact_guard` (invariant 11);
otherwise the template answer is shown.
"""
import re

LABEL_BN = {
    "fee": "সেবামূল্য / ফি", "processing_time": "সময়সীমা", "required_documents": "প্রয়োজনীয় কাগজপত্র",
    "documents_source": "কাগজপত্র / ফরম প্রাপ্তিস্থান", "service_place": "সেবা প্রদানের স্থান",
    "procedure": "সেবা প্রদান পদ্ধতি", "responsible_officer": "দায়িত্বপ্রাপ্ত কর্মকর্তা ও যোগাযোগ",
    "grievance_route": "অভিযোগ / আপিল", "eligibility": "যোগ্যতা / শর্ত", "legal_basis": "আইন / বিধি",
    "description": "বিবরণ",
}
OVERVIEW_ORDER = ["fee", "processing_time", "required_documents", "service_place", "procedure", "responsible_officer"]
NOT_STATED = "চার্টারে উল্লেখ নেই"


# When the asked field is empty in a record, the closest related fields often hold the answer (e.g. grievance-route
# tables list the escalation contact under "যোগাযোগের ঠিকানা" -> responsible_officer). Fallback values are shown
# with their own label, so the citizen sees which field they come from.
FALLBACK = {
    "grievance_route": ["responsible_officer"],
    "service_place": ["documents_source", "procedure", "responsible_officer"],
    "required_documents": ["documents_source", "procedure"],
    "documents_source": ["required_documents", "service_place"],
    "procedure": ["service_place", "required_documents"],
    "responsible_officer": ["grievance_route", "service_place"],
    "fee": ["description"], "processing_time": ["procedure"], "eligibility": ["procedure", "description"],
}
FEE_TABLE = re.compile(r"(^|::)fee|ফি|মূল্য|চার্জ")


NUMS = re.compile(r"\d+")


def pick_variant(variants, question):
    """The single variant whose label numbers are all stated in the question (e.g. '৪৮ পাতা - ১০ বছর' <- '48 pages,
    10 years'), else None (all variants are shown; the slot is unresolved)."""
    from matcher.normalize import normalize
    qn = set(NUMS.findall(normalize(question or "")))
    hits = [k for k in variants if (ln := set(NUMS.findall(normalize(k)))) and ln <= qn]
    return hits[0] if len(hits) == 1 else None


def is_variant_fee_table(record, field):
    return field == "fee" and not (record.get("canon") or {}).get("fee") and \
        bool(FEE_TABLE.search(record["id"] + " " + (record.get("service_name") or "")))


def field_value(record, field, question=None):
    """(value, used_field, labels) for `field`, with related-field fallback; prose records return the passage."""
    canon = record.get("canon") or {}
    if record.get("kind") == "prose":
        return record.get("text") or "", "passage", []
    if is_variant_fee_table(record, field):
        variants = {k: v for k, v in (record.get("fields_resolved") or {}).items() if v and k not in ("সেবার নাম",)}
        if variants:                                       # variant table, e.g. e-passport: pages x validity -> fee
            unit = f" {record['unit']}" if record.get("unit") else ""
            numeric = {k: v for k, v in variants.items() if NUMS.fullmatch(str(v).strip())}
            k = pick_variant(numeric, question) if question else None
            if k:                                          # the question names the variant (slot filled)
                return f"{k}: {variants[k]}{unit}", "fee_variant", [k]
            return "; ".join(f"{k}: {v}{unit if k in numeric else ''}" for k, v in variants.items()), "fee_variants", list(variants)
    for f in [field] + FALLBACK.get(field, []):
        if canon.get(f):
            return canon[f], f, (record.get("canon_labels") or {}).get(f, [])
    return "", field, []


def fact(record, field, question=None, reader_model="auto"):
    if question and not is_variant_fee_table(record, field):
        from system import reader
        pick = reader.select(record, field, question, model=reader_model)
        if pick is not None:                               # Pillar A reader: the verbatim cell that answers the field
            label, value, mapped = pick
            ref = dict(record.get("source_ref") or {})
            ref.update(record_id=record["id"], field=mapped, labels=[label])
            used = mapped if mapped in LABEL_BN else field
            if mapped == "passage":                        # prose: the best sentence window of the passage
                return {"field": field, "used_field": "passage", "label_bn": "চার্টারের অনুচ্ছেদ থেকে",
                        "column_label": None, "value": value, "stated": True, "fallback": True,
                        "source_ref": ref, "selected_by": "reader"}
            return {"field": field, "used_field": used, "label_bn": label if mapped != field else LABEL_BN.get(field, label),
                    "column_label": label, "value": value, "stated": True, "fallback": mapped != field,
                    "source_ref": ref, "selected_by": "reader"}
    value, used, labels = field_value(record, field, question)
    ref = dict(record.get("source_ref") or {})
    ref.update(record_id=record["id"], field=used, labels=labels)
    return {"field": field, "used_field": used, "label_bn": LABEL_BN.get(used, LABEL_BN.get(field, field)),
            "value": value or None, "stated": bool(value), "fallback": used != field, "source_ref": ref}


def compose(record, asks_for, question=None, reader_model="auto"):
    fields = [f for f in asks_for if f != "overview"] or OVERVIEW_ORDER
    facts = [fact(record, f, question, reader_model) for f in fields]
    head = f"{record.get('office', '')} — {record.get('service_name', '')}"
    lines = [head]
    for x in facts:
        lines.append(f"• {x['label_bn']}: {x['value'] if x['stated'] else NOT_STATED}")
    if record.get("last_updated"):
        lines.append(f"(চার্টার হালনাগাদ: {record['last_updated']})")
    return {"text": "\n".join(lines), "facts": facts, "record_id": record["id"],
            "service_name": record.get("service_name"), "office": record.get("office"),
            "charter_version": record.get("version"), "last_updated": record.get("last_updated")}


NUM = re.compile(r"[0-9০-৯][0-9০-৯,./-]*")


BN = str.maketrans("০১২৩৪৫৬৭৮৯", "0123456789")


def fact_guard(llm_text, facts):
    """Every number in an LLM rephrase must occur in some record fact value (invariant 11). Digits are compared
    after mapping Bangla digits to ASCII, so "৫০০" in the record allows "500" in the rephrase and vice versa."""
    allowed = " ".join(f["value"] or "" for f in facts).translate(BN)
    return all(n.translate(BN).rstrip(".,/-") in allowed for n in NUM.findall(llm_text))
