"""PDC Assignment 2 - Food-101 training / retraining on Kaggle (GPU T4 x2).

Case 1 - first run (no model.pt in the checkpoint dataset):
    ImageNet-pretrained ResNet-50, all of train.txt, FIRST_EPOCHS epochs.
    Epoch 1 runs on 1 GPU, the rest on 2 GPUs (DataParallel), so the log
    gives the 1-GPU vs 2-GPU epoch time for the Speedup section.
Case 2 - retrain (checkpoint has model.pt):
    load it, train 5 epochs on the new batch rows + 30,000 random train.txt images.
Both cases evaluate top-1 accuracy on test.txt and write model.pt + metrics.json
to /kaggle/working (downloaded by Jenkins with `kaggle kernels output`).
"""
import os, sys, json, time, glob, random, math
import torch, torch.nn as nn
import torchvision
from torchvision import transforms as T
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import csv

STUDENT_ID = "SP22-BDS-022"
BATCH_SLUG = "sp22-bds-022-batches"
CKPT_SLUG = "sp22-bds-022-checkpoint"
INPUT = os.environ.get("INPUT_ROOT", "/kaggle/input")
OUT = os.environ.get("OUT_DIR", "/kaggle/working")
FIRST_EPOCHS = int(os.environ.get("FIRST_EPOCHS", 16))   # upper bound is 20, see time budget
MAX_EPOCHS = 20
BUDGET_MIN = float(os.environ.get("BUDGET_MIN", 70))      # first run must land in 30-90 min
IMG = int(os.environ.get("IMG", 176))                       # train/test crop size
RESIZE = round(IMG * 256 / 224)                             # test: resize shorter side, then center crop
RETRAIN_EPOCHS = int(os.environ.get("RETRAIN_EPOCHS", 5))
RETRAIN_EXTRA = int(os.environ.get("RETRAIN_EXTRA", 30000))
BATCH = int(os.environ.get("BATCH", 128))
SEED = 1577504865
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1) * 255
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1) * 255


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- locate inputs
def find_dir(name):
    """Kaggle mounts datasets at /kaggle/input/<slug> or /kaggle/input/datasets/<owner>/<slug>."""
    for pat in (f"{INPUT}/{name}", f"{INPUT}/*/{name}", f"{INPUT}/*/*/{name}"):
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[0]
    return None


def find_file(root, pattern):
    hits = sorted(glob.glob(os.path.join(root, "**", pattern), recursive=True)) if root else []
    return hits


def find_food_dir():
    known = f"{INPUT}/datasets/dansbecker/food-101/food-101/food-101"
    if os.path.exists(f"{known}/meta/classes.txt"):
        return known
    for pat in (f"{INPUT}/*/meta/classes.txt", f"{INPUT}/*/*/meta/classes.txt",
                f"{INPUT}/*/*/*/meta/classes.txt", f"{INPUT}/*/*/*/*/meta/classes.txt",
                f"{INPUT}/*/*/*/*/*/meta/classes.txt"):
        hits = glob.glob(pat)
        if hits:
            return os.path.dirname(os.path.dirname(hits[0]))
    sys.exit("ERROR: Food-101 dataset not found under " + INPUT)


# ---------------------------------------------------------------- data
def load_image(path):
    """Same loader is used by the web app, so /predict matches the test evaluation."""
    im = Image.open(path)
    im.draft("RGB", (IMG, IMG))  # JPEG decoded at 1/2 scale when big enough: ~4x less CPU
    return im.convert("RGB")


train_tf = T.Compose([T.RandomResizedCrop(IMG, scale=(0.35, 1.0)), T.RandomHorizontalFlip(),
                      T.PILToTensor()])
test_tf = T.Compose([T.Resize(RESIZE), T.CenterCrop(IMG), T.PILToTensor()])


class FoodDS(Dataset):
    def __init__(self, items, img_dir, tf):
        self.items, self.img_dir, self.tf = items, img_dir, tf

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        image_id, y = self.items[i]
        return self.tf(load_image(os.path.join(self.img_dir, image_id + ".jpg"))), y


def read_ids(path):
    return [l.strip() for l in open(path) if l.strip()]


def to_gpu(x):
    x = x.cuda(non_blocking=True).float()
    return ((x - MEAN.cuda()) / STD.cuda()).contiguous(memory_format=torch.channels_last)


# ---------------------------------------------------------------- train / eval
def run_epoch(model, loader, opt, sched, scaler, crit):
    model.train()
    seen, correct, loss_sum = 0, 0, 0.0
    for x, y in loader:
        x, y = to_gpu(x), y.cuda(non_blocking=True)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(x)
            loss = crit(out, y)
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        sched.step()
        seen += y.size(0)
        correct += (out.argmax(1) == y).sum().item()
        loss_sum += loss.item() * y.size(0)
    return loss_sum / seen, correct / seen


@torch.no_grad()
def evaluate(model, loader):
    model.eval()
    seen, correct = 0, 0
    for x, y in loader:
        x, y = to_gpu(x), y.cuda(non_blocking=True)
        with torch.autocast("cuda", dtype=torch.float16):
            out = model(x)
        seen += y.size(0)
        correct += (out.argmax(1) == y).sum().item()
    return correct / seen


PLAN = {"total_steps": 1, "warmup": 0}


def make_sched(opt, total_steps, warmup):
    PLAN.update(total_steps=total_steps, warmup=warmup)  # total_steps can be changed later

    def f(step):
        w, tot = PLAN["warmup"], PLAN["total_steps"]
        if step < w:
            return (step + 1) / w
        p = (step - w) / max(1, tot - w)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, p)))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    torch.backends.cudnn.benchmark = True
    t_start = time.time()

    n_gpu = torch.cuda.device_count()
    log(f"GPU count: {n_gpu}")
    for i in range(n_gpu):
        log(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
    if n_gpu == 0:
        sys.exit("ERROR: no GPU - enable GPU T4 x2 for this kernel")

    food = find_food_dir()
    img_dir = os.path.join(food, "images")
    classes = read_ids(os.path.join(food, "meta", "classes.txt"))
    cidx = {c: i for i, c in enumerate(classes)}
    log("Food-101:", food, "| classes:", len(classes))

    bdir = find_dir(BATCH_SLUG)
    cdir = find_dir(CKPT_SLUG)
    log("batch dataset:", bdir, "| checkpoint dataset:", cdir)
    train_ids = read_ids(find_file(bdir, "train.txt")[0])
    test_ids = read_ids(find_file(bdir, "test.txt")[0])
    log(f"train.txt={len(train_ids)} test.txt={len(test_ids)}")
    lbl = lambda i: cidx[i.split("/")[0]]

    ckpts = find_file(cdir, "model.pt")
    workers = min(8, 2 * (os.cpu_count() or 2))  # extra workers hide file-read latency
    test_loader = DataLoader(FoodDS([(i, lbl(i)) for i in test_ids], img_dir, test_tf),
                             batch_size=BATCH * 2, shuffle=False, num_workers=workers,
                             pin_memory=True, persistent_workers=True)

    base = torchvision.models.resnet50()
    base.fc = nn.Linear(base.fc.in_features, len(classes))
    crit = nn.CrossEntropyLoss(label_smoothing=0.1)
    scaler = torch.amp.GradScaler("cuda")
    extra = {}

    if not ckpts:
        # ------------------------------------------------ case 1: first full training
        log("MODE: first run (no checkpoint) - ImageNet-pretrained ResNet-50")
        pre = torchvision.models.resnet50(weights=torchvision.models.ResNet50_Weights.IMAGENET1K_V2)
        sd = {k: v for k, v in pre.state_dict().items() if not k.startswith("fc.")}
        base.load_state_dict(sd, strict=False)
        items = [(i, lbl(i)) for i in train_ids]
        epochs, lr, batch_name = FIRST_EPOCHS, 0.04, "none"
    else:
        # ------------------------------------------------ case 2: retrain on new batch
        log("MODE: retrain from", ckpts[0])
        ck = torch.load(ckpts[0], map_location="cpu")
        base.load_state_dict(ck["state_dict"])
        old_metrics_f = find_file(cdir, "metrics.json")
        old = json.load(open(old_metrics_f[0])) if old_metrics_f else {}
        batches = find_file(bdir, "batch_*.csv")
        if not batches:
            sys.exit("ERROR: checkpoint exists but no batch_*.csv in the batch dataset")
        bfile = batches[-1]
        batch_name = os.path.splitext(os.path.basename(bfile))[0]
        rows = []
        with open(bfile, newline="") as f:
            for r in csv.DictReader(f):
                iid, lab = (r.get("image_id") or "").strip(), (r.get("label") or "").strip()
                if iid and lab in cidx and os.path.exists(os.path.join(img_dir, iid + ".jpg")):
                    rows.append((iid, cidx[lab]))  # class always from the label column
        log(f"batch {batch_name}: {len(rows)} usable rows")
        extra_ids = random.Random(SEED).sample(train_ids, min(RETRAIN_EXTRA, len(train_ids)))
        items = rows + [(i, lbl(i)) for i in extra_ids]
        epochs, lr = RETRAIN_EPOCHS, 0.004

    base = base.cuda().to(memory_format=torch.channels_last)
    train_loader = DataLoader(FoodDS(items, img_dir, train_tf), batch_size=BATCH, shuffle=True,
                              num_workers=workers, pin_memory=True, drop_last=True,
                              persistent_workers=True)
    opt = torch.optim.SGD(base.parameters(), lr=lr, momentum=0.9, nesterov=True, weight_decay=5e-5)
    steps = epochs * len(train_loader)
    sched = make_sched(opt, steps, warmup=len(train_loader) // 2 if not ckpts else 0)
    multi = nn.DataParallel(base) if n_gpu > 1 else base
    log(f"training on {len(items)} images, up to {epochs} epochs, img {IMG}, batch {BATCH}, "
        f"lr {lr}, {workers} loader workers")

    t_train = time.time()
    ep = 0
    while ep < epochs:
        ep += 1
        # first run: epoch 1 on a single GPU to measure the 1-GPU epoch time
        model = base if (not ckpts and ep == 1) else multi
        g = 1 if model is base else n_gpu
        t0 = time.time()
        loss, acc = run_epoch(model, train_loader, opt, sched, scaler, crit)
        dt = time.time() - t0
        log(f"epoch {ep}/{epochs} on {g} GPU(s): loss {loss:.3f} train_acc {acc:.3f} time {dt:.1f}s")
        if not ckpts and ep == 1:
            extra["epoch_seconds_1gpu"] = round(dt, 1)
        if not ckpts and ep == 2:
            extra["epoch_seconds_2gpu"] = round(dt, 1)
            # time budget: choose the epoch count so the whole first run takes ~BUDGET_MIN
            spent = time.time() - t_train
            eval_est = dt * len(test_ids) / max(1, len(items)) * 0.6
            fit = int((BUDGET_MIN * 60 - spent - eval_est) // dt) + 2
            new_epochs = max(3, min(MAX_EPOCHS, fit))
            if new_epochs != epochs:
                log(f"time budget {BUDGET_MIN:.0f} min: {epochs} -> {new_epochs} epochs")
                epochs = new_epochs
                PLAN["total_steps"] = epochs * len(train_loader)

    test_acc = evaluate(multi, test_loader)
    minutes = (time.time() - t_train) / 60
    log(f"TEST top-1 accuracy: {test_acc:.4f}  ({minutes:.1f} min)")

    if not ckpts:
        gpus, train_minutes = n_gpu, round(minutes, 1)
        if "epoch_seconds_1gpu" in extra and "epoch_seconds_2gpu" in extra:
            extra["speedup"] = round(extra["epoch_seconds_1gpu"] / extra["epoch_seconds_2gpu"], 2)
    else:
        # gpus and train_minutes always describe the first full training run
        gpus, train_minutes = old.get("gpus", n_gpu), old.get("train_minutes", round(minutes, 1))
        extra["retrain_minutes"] = round(minutes, 1)

    extra["epochs"] = epochs
    torch.save({"arch": "resnet50", "classes": classes, "img_size": IMG, "resize": RESIZE,
                "state_dict": base.state_dict()},
               os.path.join(OUT, "model.pt"))
    metrics = {"accuracy": round(test_acc, 4), "model_version": "build-0",
               "trained_on_batch": batch_name, "gpus": gpus, "train_minutes": train_minutes,
               "student_id": STUDENT_ID, **extra}
    json.dump(metrics, open(os.path.join(OUT, "metrics.json"), "w"), indent=2)
    log("metrics.json:", json.dumps(metrics))
    log(f"total kernel time {(time.time() - t_start) / 60:.1f} min")


if __name__ == "__main__":
    main()
