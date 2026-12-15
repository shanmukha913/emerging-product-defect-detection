"""Conservative exact-field matching between SaferProducts and CPSC records."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import pandas as pd

from src.data_processing.quality import find_column, normalize_identity

MISSING_IDENTIFIERS = {
    "", "unknown", "n/a", "na", "not applicable", "not known",
    "i don't know", "i don\u2019t know", "i don\ufffdt know", "i dont know",
    "i do not know", "dont know", "don't know", "don\ufffdt know", "do not know",
    "none", "null", "unsure", "not sure", "not available", "unavailable",
    "unk", "unkown", "not listed", "none found", "none shown", "none visible",
    "none provided", "no upc", "no upc code", "not on product", "not provided",
    "not found", "cannot find", "multiple", "see photo", "see photos", "see above",
    "no longer have", "do not have", "don't have", "dont have", "i don't have it",
    "not shown", "redacted", "[redacted]",
}


def _column(frame: pd.DataFrame, aliases: Iterable[str]) -> str | None:
    return find_column(frame, aliases)


def _keys(values: pd.Series) -> pd.Series:
    normalized = values.map(normalize_identity)
    placeholder_view = normalized.str.strip("'\"")
    placeholders = placeholder_view.isin(MISSING_IDENTIFIERS) | placeholder_view.str.fullmatch(
        r"[?.,-]+"
    )
    return normalized.mask(placeholders, "")


def _row_ids(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame({"row_id": range(len(frame))})


def _make_pairs(
    incidents: pd.DataFrame,
    recalls: pd.DataFrame,
    incident_keys: list[pd.Series],
    recall_keys: list[pd.Series],
    method: str,
) -> pd.DataFrame:
    if not incident_keys or not recall_keys:
        return pd.DataFrame(columns=["incident_row", "recall_row", "method"])
    left = _row_ids(incidents)
    right = _row_ids(recalls)
    for index, values in enumerate(incident_keys):
        left[f"key_{index}"] = values
    for index, values in enumerate(recall_keys):
        right[f"key_{index}"] = values
    key_names = [f"key_{index}" for index in range(len(incident_keys))]
    left = left.loc[left[key_names].ne("").all(axis=1)]
    right = right.loc[right[key_names].ne("").all(axis=1)]
    if left.empty or right.empty:
        return pd.DataFrame(columns=["incident_row", "recall_row", "method"])
    pairs = left.merge(right, on=key_names, how="inner")
    return (
        pairs.rename(columns={"row_id_x": "incident_row", "row_id_y": "recall_row"})
        [["incident_row", "recall_row"]]
        .drop_duplicates()
        .assign(method=method)
    )


def _exact_identifier_pairs(
    incidents: pd.DataFrame, recalls: pd.DataFrame
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    methods: list[pd.DataFrame] = []
    availability: dict[str, dict[str, Any]] = {}

    incident_upc = _column(incidents, ("upc", "upccode", "gtin"))
    recall_upc = _column(recalls, ("upc", "upccode", "gtin"))
    if incident_upc and recall_upc:
        left_upc, right_upc = _keys(incidents[incident_upc]), _keys(recalls[recall_upc])
        methods.append(_make_pairs(incidents, recalls, [left_upc], [right_upc], "exact UPC"))
        availability["UPC"] = {
            "incident_column": incident_upc,
            "recall_column": recall_upc,
            "shared_distinct_values": len(set(left_upc) & set(right_upc) - {""}),
        }
    else:
        availability["UPC"] = {
            "incident_column": incident_upc,
            "recall_column": recall_upc,
            "shared_distinct_values": 0,
        }

    incident_model = _column(
        incidents, ("model", "modelnumber", "modelno", "modelname", "modelnameornumber")
    )
    recall_model = _column(
        recalls, ("model", "modelnumber", "modelno", "modelname", "modelnameornumber")
    )
    incident_mfr = _column(
        incidents,
        ("manufacturer", "manufacturername", "manufacturerimporterprivatelabelername"),
    )
    recall_mfr = _column(
        recalls, ("manufacturer", "manufacturers", "importers", "manufacturername")
    )
    if incident_model and recall_model and incident_mfr and recall_mfr:
        left_model, right_model = _keys(incidents[incident_model]), _keys(recalls[recall_model])
        left_mfr, right_mfr = _keys(incidents[incident_mfr]), _keys(recalls[recall_mfr])
        methods.append(
            _make_pairs(
                incidents, recalls, [left_model, left_mfr], [right_model, right_mfr],
                "exact model + manufacturer",
            )
        )
        availability["model + manufacturer"] = {
            "incident_column": f"{incident_model} + {incident_mfr}",
            "recall_column": f"{recall_model} + {recall_mfr}",
            "shared_distinct_values": len(
                set(zip(left_model, left_mfr)) & set(zip(right_model, right_mfr))
                - {("", "")}
            ),
        }
    else:
        availability["model + manufacturer"] = {
            "incident_column": (
                f"{incident_model} + {incident_mfr}" if incident_model and incident_mfr
                else incident_model or incident_mfr
            ),
            "recall_column": (
                f"{recall_model} + {recall_mfr}" if recall_model and recall_mfr
                else recall_model or recall_mfr
            ),
            "shared_distinct_values": 0,
        }

    product_id_aliases = (
        "productidentifier", "productid", "uniqueproductidentifier",
        "uniqueproductid", "productserialidentifier",
    )
    incident_product_id = _column(incidents, product_id_aliases)
    recall_product_id = _column(recalls, product_id_aliases)
    if incident_product_id and recall_product_id:
        left_id, right_id = _keys(incidents[incident_product_id]), _keys(recalls[recall_product_id])
        methods.append(
            _make_pairs(
                incidents, recalls, [left_id], [right_id], "exact product identifier"
            )
        )
        shared_ids = len(set(left_id) & set(right_id) - {""})
    else:
        shared_ids = 0
    availability["product identifier"] = {
        "incident_column": incident_product_id,
        "recall_column": recall_product_id,
        "shared_distinct_values": shared_ids,
    }

    if not methods:
        return pd.DataFrame(columns=["incident_row", "recall_row", "method"]), availability
    return pd.concat(methods, ignore_index=True).drop_duplicates(
        ["incident_row", "recall_row"], keep="first"
    ), availability


def match_products(incidents: pd.DataFrame, recalls: pd.DataFrame) -> dict[str, Any]:
    """Return exact identifier links and manual-review candidates, without fuzzy matching."""
    incident_name = _column(
        incidents, ("productname", "productdescription", "producttitle", "name of product")
    )
    recall_name = _column(recalls, ("name of product", "productname", "productdescription"))
    incident_mfr = _column(
        incidents,
        ("manufacturer", "manufacturername", "manufacturerimporterprivatelabelername"),
    )
    recall_mfr = _column(
        recalls, ("manufacturers", "manufacturer", "manufacturername")
    )

    exact_pairs, identifier_fields = _exact_identifier_pairs(incidents, recalls)
    exact_incident_rows = set(exact_pairs["incident_row"].astype(int))
    exact_recall_rows = set(exact_pairs["recall_row"].astype(int))

    candidate_pairs = pd.DataFrame(columns=["incident_row", "recall_row", "method"])
    candidate_fields = {
        "incident_product_column": incident_name,
        "recall_product_column": recall_name,
        "incident_manufacturer_column": incident_mfr,
        "recall_manufacturer_column": recall_mfr,
    }
    if all((incident_name, recall_name, incident_mfr, recall_mfr)):
        left_name, right_name = _keys(incidents[incident_name]), _keys(recalls[recall_name])
        left_mfr, right_mfr = _keys(incidents[incident_mfr]), _keys(recalls[recall_mfr])
        left = _row_ids(incidents).assign(product=left_name, manufacturer=left_mfr)
        right = _row_ids(recalls).assign(product=right_name, manufacturer=right_mfr)
        keys = ["product", "manufacturer"]
        left = left.loc[left[keys].ne("").all(axis=1)]
        right = right.loc[right[keys].ne("").all(axis=1)]
        if not left.empty and not right.empty:
            candidate_pairs = (
                left.merge(right, on=keys, how="inner")
                .rename(columns={"row_id_x": "incident_row", "row_id_y": "recall_row"})
                [["incident_row", "recall_row"]]
                .drop_duplicates()
                .assign(method="product name + manufacturer (manual review)")
            )
            candidate_pairs = candidate_pairs.loc[
                ~candidate_pairs["incident_row"].isin(exact_incident_rows)
                & ~candidate_pairs.set_index(["incident_row", "recall_row"]).index.isin(
                    exact_pairs.set_index(["incident_row", "recall_row"]).index
                )
            ].reset_index(drop=True)
        identifier_fields["product name + manufacturer"] = {
            "incident_column": f"{incident_name} + {incident_mfr}",
            "recall_column": f"{recall_name} + {recall_mfr}",
            "shared_distinct_values": len(
                set(zip(left_name, left_mfr)) & set(zip(right_name, right_mfr)) - {("", "")}
            ),
        }
    else:
        identifier_fields["product name + manufacturer"] = {
            "incident_column": f"{incident_name} + {incident_mfr}",
            "recall_column": f"{recall_name} + {recall_mfr}",
            "shared_distinct_values": 0,
        }

    exact_incident_rows = set(exact_pairs["incident_row"].astype(int))
    candidate_incident_rows = set(candidate_pairs["incident_row"].astype(int))
    exact_recall_rows = set(exact_pairs["recall_row"].astype(int))
    candidate_recall_rows = set(candidate_pairs["recall_row"].astype(int))
    total_incidents, total_recalls = len(incidents), len(recalls)
    recall_id_column = _column(recalls, ("recallnumber",))

    def distinct_recall_ids(rows: set[int]) -> int:
        if recall_id_column is None or not rows:
            return len(rows)
        values = recalls.iloc[sorted(rows)][recall_id_column].astype("string").fillna("").str.strip()
        return int(values[values.ne("")].nunique())

    def ambiguous_count(pairs: pd.DataFrame, group: str, other: str) -> int:
        if pairs.empty:
            return 0
        counts = pairs.groupby(group)[other].nunique()
        return int((counts > 1).sum())

    examples: list[dict[str, Any]] = []
    for pair_frame in (exact_pairs, candidate_pairs):
        for pair in pair_frame.head(10).itertuples(index=False):
            incident_row, recall_row = int(pair.incident_row), int(pair.recall_row)
            report_no = _column(incidents, ("reportno", "reportnumber"))
            recall_no = _column(recalls, ("recallnumber",))
            examples.append({
                "method": pair.method,
                "report_no": incidents.iloc[incident_row][report_no] if report_no else incident_row,
                "recall_no": recalls.iloc[recall_row][recall_no] if recall_no else recall_row,
                "incident_product": (
                    incidents.iloc[incident_row][incident_name] if incident_name else ""
                ),
                "recall_product": recalls.iloc[recall_row][recall_name] if recall_name else "",
                "incident_manufacturer": (
                    incidents.iloc[incident_row][incident_mfr] if incident_mfr else ""
                ),
                "recall_manufacturer": (
                    recalls.iloc[recall_row][recall_mfr] if recall_mfr else ""
                ),
            })
            if len(examples) >= 20:
                break
        if len(examples) >= 20:
            break

    def percent(count: int, total: int) -> float:
        return round(count * 100 / total, 4) if total else 0.0

    return {
        "incident_records": total_incidents,
        "recall_records": total_recalls,
        "exact_incident_records": len(exact_incident_rows),
        "exact_recall_records": len(exact_recall_rows),
        "exact_recall_ids": distinct_recall_ids(exact_recall_rows),
        "exact_incident_percent": percent(len(exact_incident_rows), total_incidents),
        "exact_recall_percent": percent(len(exact_recall_rows), total_recalls),
        "candidate_incident_records": len(candidate_incident_rows),
        "candidate_recall_records": len(candidate_recall_rows),
        "candidate_recall_ids": distinct_recall_ids(candidate_recall_rows),
        "candidate_pairs": len(candidate_pairs),
        "candidate_incident_percent": percent(len(candidate_incident_rows), total_incidents),
        "candidate_recall_percent": percent(len(candidate_recall_rows), total_recalls),
        "unmatched_incident_records": total_incidents - len(exact_incident_rows | candidate_incident_rows),
        "unmatched_recall_records": total_recalls - len(exact_recall_rows | candidate_recall_rows),
        "ambiguous_exact_incidents": ambiguous_count(exact_pairs, "incident_row", "recall_row"),
        "ambiguous_exact_recalls": ambiguous_count(exact_pairs, "recall_row", "incident_row"),
        "ambiguous_candidate_incidents": ambiguous_count(
            candidate_pairs, "incident_row", "recall_row"
        ),
        "ambiguous_candidate_recalls": ambiguous_count(
            candidate_pairs, "recall_row", "incident_row"
        ),
        "identifier_fields": identifier_fields,
        "examples": examples,
        "exact_pairs": exact_pairs,
        "candidate_pairs_frame": candidate_pairs,
        "rules": (
            "Priority: exact UPC; exact model + normalized manufacturer; shared structured "
            "product identifier; then exact normalized product-name + manufacturer candidate. "
            "The last rule is not verified identity. Approximate text similarity is not used."
        ),
    }
