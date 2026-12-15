# Product Matching Feasibility Report

Incident report records examined: **70,000**. CPSC records with a Recall Number examined: **10,175**.

## Available matching fields

| Priority / field | SaferProducts column | CPSC column | Shared values |
|---|---|---|---:|
| UPC | `UPC` | `None` | 0 |
| model + manufacturer | `Model Name or Number + Manufacturer / Importer / Private Labeler Name` | `Manufacturers` | 0 |
| product identifier | `None` | `None` | 0 |
| product name + manufacturer | `Product Description + Manufacturer / Importer / Private Labeler Name` | `Name of product + Manufacturers` | 0 |

The CPSC source has no dedicated UPC, model-number, or product-identifier field. SaferProducts does contain structured `UPC` and `Model Name or Number` fields, but free-text CPSC descriptions were not parsed as identifiers. The CPSC `Recall Number` is an event identifier, not a product identifier. Therefore exact identifier matching under priorities 1–3 cannot be established from these schemas. SaferProducts `Product Code` is a category classification code, not an individual product identifier.

## Results

| Match class | Incident records | % of incident records | CPSC records linked | % of CPSC records |
|---|---:|---:|---:|---:|
| Exact structured identifier match | 0 | 0.0000% | 0 records / 0 distinct recall IDs | 0.0000% |
| Exact product-name + manufacturer text (manual review only) | 0 | 0.0000% | 0 | 0.0000% |
| Unmatched | 70,000 | 100.0000% | 10,175 | 100.0000% |

- Candidate link pairs for manual review: 0.
- Distinct recall IDs among candidate links: 0.
- Ambiguous exact-linked incident records / recall records: 0 / 0.
- Ambiguous candidate incident records / recall records: 0 / 0.
- Rules: Priority: exact UPC; exact model + normalized manufacturer; shared structured product identifier; then exact normalized product-name + manufacturer candidate. The last rule is not verified identity. Approximate text similarity is not used.

Exact product-name and manufacturer text remains a candidate, not confirmed identity. Text similarity is not used. No rows were removed from either source; unmatched and ambiguous records remain available in the original inputs.

## Candidate examples

- No exact identifier links or exact-text product-name + manufacturer candidates were found.

## Date-ordered candidate links

- Candidate pairs with a CPSC announcement date: 0.
- Candidate pairs whose SaferProducts `Report Date` predates the CPSC date: 0.
- Candidate pairs whose `Publication Date` predates the CPSC date: 0.
- Candidate pairs whose `Publication Date` is on/after the CPSC date: 0.

These counts are based only on exact product-name + manufacturer candidates and do not establish verified pre-recall complaint histories.
