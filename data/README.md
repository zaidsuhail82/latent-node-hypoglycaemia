# Data

No data is included in this repository. Both cohorts are available from their owners.

| Dataset | People | Access | Where the notebook expects it |
|---|---:|---|---|
| [OhioT1DM](http://smarthealth.cs.ohio.edu/OhioT1DM-dataset.html) | 12 | Released by Ohio University under a data use agreement. Request it yourself; please do not redistribute it. | `MyDrive/OhioT1DM`, the 24 XML files (train and test for each person) |
| [AZT1D](https://arxiv.org/abs/2506.14789) | 25 | Public. See the dataset paper for the download. | `MyDrive/AZT1DM`, the 25 `Subject` CSV files |

The paths are set at the top of the configuration cell in the notebook (`OHIO_DIR`, `AZ_DIR`) and can point anywhere.

How the data is prepared, from five minute regridding and gap handling to the insulin and carbohydrate on board features, is described in Chapter 3 of the dissertation.
