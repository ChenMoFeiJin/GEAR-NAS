from gear_nas.official_search import Phase, Repository, SearchPlan
from gear_nas.search_cost import SearchCostMethod, Setting

DARTS = SearchPlan(
    method=SearchCostMethod.DARTS,
    repository=Repository(
        name="darts",
        url="https://github.com/quark0/darts",
        commit="f276dd346a09ae3160f8e3aca5c7b193fda1da37",
        directory="cnn",
        patch="darts.patch",
    ),
    data_argument="--data",
    arguments=("--unrolled",),
    complete=(Phase(name="search", iterations=(50 * 391,)),),
    settings=(
        Setting(
            name="search setting",
            value=(
                "batch 64, 50 epochs, 8 cells, 16 initial channels, "
                "second-order (unrolled) architecture update, 25k/25k split "
                "of the CIFAR-10 training set"
            ),
            source="official defaults of train_search.py",
        ),
        Setting(
            name="iterations",
            value="50 x ceil(25000 / 64) = 19550",
            source="batch size and epochs above",
        ),
        Setting(
            name="changes to the official code",
            value=(
                "PyTorch 2 and NumPy 2 API updates; logs the time and the "
                "peak allocated memory at every report and stops after "
                "MAX_STEPS iterations"
            ),
            source="patches/darts.patch",
        ),
    ),
)

PDARTS = SearchPlan(
    method=SearchCostMethod.PDARTS,
    repository=Repository(
        name="pdarts",
        url="https://github.com/chenxin061/pdarts",
        commit="b880e8733010403307fe6a9bf7f02612fbc424ca",
        directory="",
        patch="pdarts.patch",
    ),
    data_argument="--tmp_data_dir",
    arguments=(
        "--add_layers",
        "6",
        "--add_layers",
        "12",
        "--dropout_rate",
        "0.1",
        "--dropout_rate",
        "0.4",
        "--dropout_rate",
        "0.7",
    ),
    complete=(Phase(name="search", iterations=(3 * 25 * 261,)),),
    estimate=(
        Phase(
            name="weights",
            iterations=(2610,) * 3,
            arguments=("--epochs", "1"),
            environment={"PDARTS_EPS_NO_ARCH": "1"},
        ),
        Phase(
            name="arch",
            iterations=(3915,) * 3,
            arguments=("--epochs", "1"),
            environment={"PDARTS_EPS_NO_ARCH": "0"},
        ),
    ),
    settings=(
        Setting(
            name="search setting",
            value=(
                "batch 96, three stages of 25 epochs with 5, 11, and 17 "
                "cells, 16 initial channels, 25k/25k split of the CIFAR-10 "
                "training set, channel sampling dropout 0.1, 0.4, and 0.7"
            ),
            source="official defaults and README command of train_search.py",
        ),
        Setting(
            name="iterations",
            value=(
                "3 x 25 x ceil(25000 / 96) = 19575; the first 10 epochs of "
                "each stage update the weights only"
            ),
            source=(
                "epochs = 25 and eps_no_arch = [10, 10, 10] of train_search.py"
            ),
        ),
        Setting(
            name="estimate",
            value=(
                "the weight-only and the architecture-update phase of each "
                "stage are timed separately, one epoch per stage"
            ),
            source="PDARTS_EPS_NO_ARCH added by the patch",
        ),
        Setting(
            name="changes to the official code",
            value=(
                "PyTorch 2 and NumPy 2 API updates; resets and logs the "
                "peak memory per stage, logs the time at every report, and "
                "stops after MAX_STEPS iterations"
            ),
            source="patches/pdarts.patch",
        ),
    ),
)

ADVRUSH = SearchPlan(
    method=SearchCostMethod.ADVRUSH,
    repository=Repository(
        name="advrush",
        url="https://github.com/nutellamok/advrush",
        commit="a15b26a4ef4e919783676b67647ec0ec8723d3b6",
        directory="advrush",
        patch="advrush.patch",
    ),
    data_argument="--data",
    arguments=(
        "--batch_size",
        "32",
        "--epochs",
        "60",
        "--a_gamma",
        "0.01",
        "--w_warmup_epochs",
        "60",
        "--loss_hessian",
        "loss_cure",
    ),
    complete=(
        Phase(
            name="search",
            iterations=(60 * 1563,),
            arguments=("--a_warmup_epochs", "50"),
        ),
    ),
    estimate=(
        Phase(
            name="warmup",
            iterations=(50 * 1563,),
            arguments=("--a_warmup_epochs", "50"),
        ),
        Phase(
            name="cure",
            iterations=(10 * 1563,),
            arguments=("--a_warmup_epochs", "0"),
            estimate_steps=60,
        ),
    ),
    settings=(
        Setting(
            name="search setting",
            value=(
                "batch 32, 60 epochs, 8 cells, 16 initial channels, the full "
                "50k CIFAR-10 training set, CURE regularizer with a_gamma 0.01"
            ),
            source=(
                "official README command; train_portion is defined by "
                "train_search.py but never used"
            ),
        ),
        Setting(
            name="iterations",
            value=(
                "60 x ceil(50000 / 32) = 93780; epochs 1-50 run without and "
                "epochs 51-60 with the CURE term (a_warmup_epochs 50)"
            ),
            source="official README command",
        ),
        Setting(
            name="estimate",
            value=(
                "epochs without and with the CURE term are timed as two runs "
                "of 200 and 60 iterations"
            ),
            source="a_warmup_epochs 50 and 0",
        ),
        Setting(
            name="changes to the official code",
            value=(
                "PyTorch 2 and NumPy 2 API updates; logs the time and the "
                "peak allocated memory at every report and stops after "
                "MAX_STEPS iterations; regularizer.py passes a scalar "
                "grad_outputs, which rescales the CURE term and leaves the "
                "cost of an iteration unchanged"
            ),
            source="patches/advrush.patch",
        ),
    ),
)
