# Source acknowledgments

The model and layer snapshots used in this study are based on [Time-Series-Library](https://github.com/thuml/Time-Series-Library) by THUML. Its [MIT notice](licenses/THUML.txt) is included. Please cite the original works for PatchTST, TimeMixer, iTransformer, DLinear, TimeXer and TimesNet when using these models.

The PVOD loader, local training interfaces and per-origin evaluation adapt the forecasting library to this protocol. The attention module omits unused Reformer and cross-scale classes. [utils/timefeatures.py](utils/timefeatures.py) retains the GluonTS copyright and [Apache 2.0 license](licenses/Apache-2.0.txt). See also the [TimeMixer project](https://github.com/kwuking/TimeMixer).

Station preprocessing and solar position use the research team's existing PVOD routines. The station observations belong to the respective providers. Consult the [source records](data/README.md) for data access, acknowledgment and use conditions.
