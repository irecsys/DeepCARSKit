# TripAdvisor v2

This dataset was collected from online reviews on tripadvisor.com. There is only one context dimension, trip type (family, couples, business, solo travel or friends). The original description mentions other user and hotel features. The interaction file contains sparse ratings and trip types.

The [interaction file](tripadvisor.inter) contains 14175 ratings from 2371 users for 2269 hotels.

## Source

The ratings and trip types were collected from public reviews on tripadvisor.com. All rights in the original review content remain with their respective owners. This dataset contains only anonymised IDs, ratings and context information; it does not include review text.

## Atomic file

Comma-separated columns appear in the following order. A token is a categorical identifier. The original ratings are numbers from 1 to 5.

| Column | Meaning |
|---|---|
| `user_id:token` | Anonymous user identifier |
| `item_id:token` | Hotel identifier |
| `rating:float` | Observed rating |
| `trip:token` | Trip type (5 values). `BUSINESS`, `COUPLES`, `FAMILY`, `FRIENDS`, `SOLO` |
| `contexts:token` | Trip type repeated as the whole situation |
| `uc_id:token` | User identifier and situation joined by an underscore |

## Statistics

The default loader averages repeated ratings for each user, situation and item before splitting. Distinct conditions are counted separately in each dimension. Averaging removes 326 extra rows.

| Measure | Raw | Loaded |
|---|---:|---:|
| Users | 2371 | 2371 |
| Hotels | 2269 | 2269 |
| Ratings | 14175 | 13849 |
| Distinct conditions | 5 | 5 |
| Distinct situations | 5 | 5 |
| User-situation pairs | 5167 | 5167 |
| Ratings at least 3 | 13276 | 12983 |
| Share at least 3 | 93.6578% | 93.7468% |

Fractions below give the exact means of repeated observations.

| Rating | Raw count | Loaded count |
|---|---:|---:|
| 1 | 236 | 229 |
| 1.5 | 0 | 1 |
| 2 | 663 | 627 |
| 2.5 | 0 | 9 |
| 3 | 2012 | 1927 |
| 10/3 | 0 | 2 |
| 3.5 | 0 | 44 |
| 11/3 | 0 | 3 |
| 3.75 | 0 | 2 |
| 4 | 5261 | 5116 |
| 4.25 | 0 | 1 |
| 13/3 | 0 | 2 |
| 4.5 | 0 | 81 |
| 14/3 | 0 | 3 |
| 5 | 6003 | 5802 |

## Citation

Zheng, Y. and Mobasher, B. and Burke, R. "Contexts Recommendation Using Multi-label Classification". Proceedings of the 13th IEEE/WIC/ACM International Conference on Web Intelligence (WI 2014), 2014, IEEE/WIC/ACM

```bibtex
@inproceedings{zheng2014contextrec,
title={Contexts Recommendation Using Multi-label Classification},
author={Zheng, Y. and Mobasher, B. and Burke, R.},
booktitle={Proceedings of the 13th IEEE/WIC/ACM International Conference on Web Intelligence (WI 2014)},
year={2014},
organization={IEEE/WIC/ACM}
}
```

## Terms of use

- This dataset is provided for non-commercial research and educational purposes only.
- If you use this dataset in a publication, please cite the paper listed under "Citation".
- Please obtain the dataset from this repository (or the CARSKit repository) instead of redistributing modified copies, and describe any preprocessing you apply.
- Do not attempt to identify the individuals behind the user IDs.
- The dataset is provided "as is", without warranty of any kind.
