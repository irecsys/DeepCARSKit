# DePaulMovie

These data were collected through surveys. Students were asked to rate movies at different times, in different locations and with different companions.

The [interaction file](depaulmovie.inter) contains 5043 ratings from 97 users for 79 movies.

## Atomic file

Comma-separated columns appear in the following order. A token is a categorical identifier. The original ratings are numbers from 1 to 5.

| Column | Meaning |
|---|---|
| `user_id:token` | Anonymous user identifier |
| `item_id:token` | Movie identifier |
| `rating:float` | Observed rating |
| `time:token` | Day category (3 values). `NA`, `Weekday`, `Weekend` |
| `location:token` | Viewing location (3 values). `Cinema`, `Home`, `NA` |
| `companion:token` | Viewing companion (4 values). `Alone`, `Family`, `NA`, `Partner` |
| `contexts:token` | Time, location and companion joined by underscores |
| `uc_id:token` | User identifier and situation joined by an underscore |

## Statistics

The default loader averages repeated ratings for each user, situation and item before splitting. Distinct conditions are counted separately in each dimension. The literal `NA` is a condition. Averaging removes 14 extra rows.

| Measure | Raw | Loaded |
|---|---:|---:|
| Users | 97 | 97 |
| Movies | 79 | 79 |
| Ratings | 5043 | 5029 |
| Distinct conditions | 10 | 10 |
| Distinct situations | 13 | 13 |
| User-situation pairs | 488 | 488 |
| Ratings at least 3 | 3594 | 3582 |
| Share at least 3 | 71.2671% | 71.2269% |

Fractions below give the exact means of repeated observations.

| Rating | Raw count | Loaded count |
|---|---:|---:|
| 1 | 822 | 822 |
| 2 | 627 | 624 |
| 2.5 | 0 | 1 |
| 3 | 1009 | 1006 |
| 3.5 | 0 | 1 |
| 4 | 1214 | 1208 |
| 4.5 | 0 | 1 |
| 5 | 1371 | 1366 |

## Citation

Zheng, Y. and Mobasher, B. and Burke, R. "CARSKit: A Java-Based Context-aware Recommendation Engine". Proceedings of the 15th IEEE International Conference on Data Mining Workshops, 2015, IEEE

```bibtex
@inproceedings{zheng2015carskit,
title={CARSKit: A Java-Based Context-aware Recommendation Engine},
author={Zheng, Yong and Mobasher, Bamshad and Burke, Robin},
booktitle={Proceedings of the 15th IEEE International Conference on Data Mining Workshops},
year={2015},
publisher={IEEE}
}
```

## Terms of use

- This dataset is provided for non-commercial research and educational purposes only.
- If you use this dataset in a publication, please cite the paper listed under "Citation".
- Please obtain the dataset from this repository (or the CARSKit repository) instead of redistributing modified copies, and describe any preprocessing you apply.
- Do not attempt to identify the individuals behind the user IDs.
- The dataset is provided "as is", without warranty of any kind.
