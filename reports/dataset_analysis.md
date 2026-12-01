# Dataset analysis

Generated from the local ISOT CSV files. These values are execution results, not assumptions.

- Total rows: 44898
- Class counts: {'fake': 23481, 'reliable': 21417}
- Empty text rows: 631
- Exact duplicate rows: 5795
- Normalised duplicate rows: 6065
- Rows containing `(Reuters)`: 21256

## Leakage warnings

- `subject` and date distributions must not be used as model features without a documented justification.
- Reuters markers and publisher-format phrases are potential publisher leakage; the preprocessing pipeline removes the common Reuters prefix.
- Duplicate removal happens before splitting to avoid train/test contamination.
- Date values are parsed defensively; unparseable values are counted and excluded from date ranges.

## Text lengths

| Label | Mean characters | Median characters |
|---|---:|---:|
| fake | 2641.92 | 2258.0 |
| reliable | 2447.56 | 2285.0 |

## Subject distribution

```text
{'fake': {'Government News': 1570, 'Middle-east': 778, 'News': 9050, 'US_News': 783, 'left-news': 4459, 'politics': 6841, 'politicsNews': 0, 'worldnews': 0}, 'reliable': {'Government News': 0, 'Middle-east': 0, 'News': 0, 'US_News': 0, 'left-news': 0, 'politics': 0, 'politicsNews': 11272, 'worldnews': 10145}}
```

## Date ranges

```text
{'fake': {'min': '2015-03-31', 'max': '2018-02-19', 'unparseable': 10}, 'reliable': {'min': '2016-01-13', 'max': '2017-12-31', 'unparseable': 0}}
```

## Frequent words

- fake: trump (89278), was (68729), his (60018), not (46721), who (43633), has (43033), you (42693), but (34685), president (28957), people (27108), her (27035), she (26996), all (26154), what (26137), one (25226), will (25165), out (24848), more (23246), been (23190), when (22723)
- reliable: trump (60263), was (48062), has (46491), his (38215), not (37001), reuters (29112), president (28700), who (27772), but (26858), will (25968), had (25709), state (21691), its (21441), after (20426), been (19639), government (19262), house (18089), new (17792), more (17591), republican (16879)
