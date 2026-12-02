from gear_nas.search_cost import Setting

SETTINGS = (
    Setting(
        name="backbone",
        value=(
            "WRN-34-10 (paper: 'WRN32-10'; 5 blocks per group, widths "
            "160/320/640), frozen, with random weights"
        ),
        source="paper p7 (Sec. 5.1), p3-4 (Eq. 6-7; the backbone is fixed)",
    ),
    Setting(
        name="dilation search network",
        value=(
            "3 cells attached to each of the 3 backbone blocks (9 cells), "
            "4-node DAG, cell width equal to the block width"
        ),
        source="paper p12 (App. A)",
    ),
    Setting(
        name="operation candidates",
        value=(
            "8: separable 3x3/5x5, dilated 3x3/5x5, average/max pooling "
            "3x3, skip, zero"
        ),
        source="paper p12 (App. A)",
    ),
    Setting(
        name="mixed operation",
        value=(
            "PC-DARTS partial channels K = 4, channel shuffle, and "
            "edge normalisation beta"
        ),
        source="paper p4 (Eq. 8-9); K = 4 is the PC-DARTS default",
    ),
    Setting(
        name="alpha/beta sharing",
        value=(
            "one alpha and beta set for normal cells, one for reduction cells"
        ),
        source="PC-DARTS default",
    ),
    Setting(
        name="data split",
        value="CIFAR-10 training set split 25k (weights) / 25k (architecture)",
        source="paper p7 (Sec. 5.1: 'split into two equal parts')",
    ),
    Setting(
        name="adversarial training of the weights",
        value=(
            "FreeAT, K = 8 replays per minibatch, eps 8/255, step size eps, "
            "perturbation carried across replays"
        ),
        source=(
            "paper p7 (FreeAT), p13 (App. C.1: K = 8); step size from FreeAT"
        ),
    ),
    Setting(
        name="weight objective",
        value=(
            "L_adv(hyb) + lambda2*c2 + rho/2*max(0, c2)^2 with "
            "c2 = L_std(hyb) - L_std(bck) on the training batch"
        ),
        source="paper p5 (Eq. 19-20)",
    ),
    Setting(
        name="architecture objective",
        value=(
            "gamma*log(E[FLOPs])^tau * L_adv,valid(hyb) + lambda1*c1 + "
            "rho/2*max(0, c1)^2"
        ),
        source="paper p4-5 (Eq. 10-11, 15-16)",
    ),
    Setting(
        name="gamma, tau, rho",
        value="gamma = 1/log(FLOPs_init)^tau (term about 1), tau = 1, rho = 1",
        source=(
            "paper p5 gives only 'gamma ... around 1.0'; tau and rho are "
            "assumptions with no effect on the cost"
        ),
    ),
    Setting(
        name="architecture step",
        value=(
            "first-order, Adam lr 6e-4, betas (0.5, 0.999), weight decay 1e-3"
        ),
        source="PC-DARTS defaults (train_search.py, architect.py)",
    ),
    Setting(
        name="adversarial validation examples",
        value=(
            "the perturbation of the validation stream is carried across "
            "steps and moved by one sign step of size eps"
        ),
        source=(
            "assumption (the paper is silent); no extra forward or backward"
        ),
    ),
    Setting(
        name="weight optimizer",
        value="SGD lr 0.1, momentum 0.9, weight decay 3e-4",
        source="PC-DARTS default",
    ),
    Setting(
        name="batch size",
        value=(
            "256 (training and validation), accumulated over two "
            "micro-batches of 128"
        ),
        source=(
            "PC-DARTS default (train_search.py); a micro-batch of 128 fits a "
            "24GB GPU"
        ),
    ),
    Setting(
        name="search epochs",
        value="15 FreeAT epochs = 120 optimisation passes (epochs x K)",
        source=(
            "paper p14 Fig. 3 (the FreeAT-8 curve ends at 120 steps), "
            "p13 (App. C.1)"
        ),
    ),
    Setting(
        name="architecture step frequency",
        value=(
            "one architecture step after every FreeAT replay; one timed "
            "iteration is one replay plus one architecture step"
        ),
        source=(
            "assumption (the paper is silent); a step per minibatch costs "
            "15 x 98 x (8 x weight + architecture) seconds instead"
        ),
    ),
)
