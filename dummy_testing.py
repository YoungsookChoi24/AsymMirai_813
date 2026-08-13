import os
from pathlib import Path
import sys

import pandas as pd
import torch
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

import asymmetry_model.mirai_localized_dif_head as mdl
import asymmetry_model.asymmetry_metrics as asym

# Register under the exact names used during training.
sys.modules["mirai_localized_dif_head"] = mdl
sys.modules["asymmetry_metrics"] = asym

from asymmetry_model.asymmetry_metrics import hybrid_asymmetry
from asymmetry_model.embed_explore import highlight_asym, resize_and_normalize
from asymmetry_model.get_asymmetries import extract_mirai_backbone
from asymmetry_model.mirai_localized_dif_head import LocalizedDifModel
from asymmetry_model.mirai_metadataset import MiraiMetadataset


def run_localized_asymmetry_process(model, eid_value, l_cc_img, r_cc_img, l_mlo_img, r_mlo_img, device):
    """Mirror LocalizedDifModel.forward while exposing the processing steps."""
    exam_list = [
        (l_cc_img, r_cc_img, "CC"),
        (l_mlo_img, r_mlo_img, "MLO"),
    ]

    batch_size = exam_list[0][0].shape[0]
    mean_asymmetry = torch.zeros(batch_size, device=device)
    count_list = torch.ones(batch_size, device=device) * len(exam_list)
    other_returns = []
    process_debug = []

    for left, right, view in exam_list:
        sub_list = torch.zeros_like(count_list)
        empty_images = torch.sum(left, dim=(1, 2, 3)) == 0
        sub_list[empty_images] = 1
        count_list = count_list - sub_list

        # if model.alignment_space == "pixel": 
        #     print(f"Flipping right image for view {view} in pixel space.")
        #     right = torch.flip(right, dims=[-1])

        left_embedding = model.backbone(left)
        right_embedding = model.backbone(right)
        print(f"View {view} left_embedding shape after backbone:", tuple(left_embedding.shape))
        print(f"View {view} right_embedding shape after backbone:", tuple(right_embedding.shape))

        # if model.alignment_space == "latent":
        #     print(f"Flipping right embedding for view {view} in latent space.")
        #     right_embedding = torch.flip(right_embedding, dims=[-1])

        if model.use_stretch:
            print(f"Applying stretch for view {view}.")
            if model.use_stretch_matrix: # doesn't need to be used for testing, but included for completeness
                left_embedding = model.matrix_stretch(left_embedding, mode=view)
                right_embedding = model.matrix_stretch(right_embedding, mode=view)
            elif "CC" in view:
                left_embedding = model.cc_stretch_params.view(1, -1, 1, 1) * left_embedding
                right_embedding = model.cc_stretch_params.view(1, -1, 1, 1) * right_embedding
            else: # MLO in view
                left_embedding = model.mlo_stretch_params.view(1, -1, 1, 1) * left_embedding
                right_embedding = model.mlo_stretch_params.view(1, -1, 1, 1) * right_embedding

        # if model.use_bn:
        #     print(f"Applying batch normalization for view {view}.")
        #     left_embedding = model.bn(left_embedding)
        #     right_embedding = model.bn(right_embedding)

        os.makedirs("/mnt/data/youngsook/AsymMirai/saved_embeddings/after_stretch", exist_ok=True)
        print(f"{view} left_embedding shape after stretch:", tuple(left_embedding.shape))
        print(f"{view} right_embedding shape after stretch:", tuple(right_embedding.shape))

        # Expected shape: [B, C, H, W]
        embeddings = {
            "left": left_embedding.detach().cpu(),
            "right": right_embedding.detach().cpu(),
        }

        for side, emb in embeddings.items():
            emb0 = emb[0]  # [C, H, W]

            # Collapse channels into one 2D image for visualization.
            vis = emb0.mean(dim=0)  # [H, W]

            vis = vis - vis.min()
            vis = vis / (vis.max() + 1e-8)

            
            save_path = os.path.join("saved_embeddings/after_stretch", f"2_{eid_value}_{view}_{side}_embedding_mean.png")
            plt.figure(figsize=(5, 5))
            plt.imshow(vis.numpy(), cmap="viridis")
            plt.title(f"{eid_value} | {view} | {side} embedding mean | {tuple(emb.shape)}")
            plt.axis("off")
            plt.colorbar(fraction=0.046, pad=0.04)
            plt.savefig(save_path, bbox_inches="tight", pad_inches=0.1, dpi=200)
            plt.close()

            print("2 Images Saved:", save_path)


        print(f"Computing asymmetry metric for view {view}.")
        asymmetry, other = model.asymmetry_metric(
            left_embedding,
            right_embedding, # check if flipping is needed based on alignment_space
            latent_h=model.latent_h,
            latent_w=model.latent_w,
            flexible=model.flexible_asymmetry,
            topk=model.topk_for_heatmap,
            save_debug=True,
            debug_dir="my_dif_outputs"
        )

        if model.topk_for_heatmap is not None:
            asymmetry = asymmetry @ model.topk_weights.view(-1, 1)
            asymmetry = asymmetry.view(-1)

        mean_asymmetry = mean_asymmetry + (asymmetry * (1 - sub_list))
        print(f"model returns asymmetry for view {view}:", asymmetry.detach().cpu())
        print(f"mean_asymmetry = mean_asymmetry + (asymmetry * (1 - {sub_list}))")
        print(f"mean_asymmetry after view {view}:", mean_asymmetry.detach().cpu())


        other_returns.append(other)
        process_debug.append(
            {
                "view": view,
                "left_embedding_shape": tuple(left_embedding.shape),
                "right_embedding_shape": tuple(right_embedding.shape),
                "raw_asymmetry": asymmetry.detach().cpu(),
                "heatmap_shape": tuple(other["heatmap"].shape),
                "y_argmin": other["y_argmin"].detach().cpu(),
                "x_argmin": other["x_argmin"].detach().cpu(),
            }
        )
    # count_list = torch.clamp(count_list, min=1)
    # averaged_asymmetry = mean_asymmetry / count_list

    # if not model.use_bn:
    #     scaled_asymmetry = (
    #         averaged_asymmetry - model.learned_asym_mean.to(device)
    #     ) / model.learned_asym_std.to(device)
    # else:
    #     scaled_asymmetry = averaged_asymmetry

    # pred = torch.sigmoid(scaled_asymmetry)
    # output = torch.stack([1 - pred, pred], dim=1)

    # return output, other_returns, {
    #     "mean_asymmetry": mean_asymmetry.detach().cpu(),
    #     "count_list": count_list.detach().cpu(),
    #     "averaged_asymmetry": averaged_asymmetry.detach().cpu(),
    #     "scaled_asymmetry": scaled_asymmetry.detach().cpu(),
    #     "views": process_debug,
    # }

    count_list = count_list.cuda()

    # Raw asymmetry score before learned mean/std normalization.
    raw_asym = mean_asymmetry / count_list

    if not model.use_bn:
        # Normalized/scaled asymmetry score used before sigmoid.
        scaled_asym = (raw_asym - model.learned_asym_mean) / model.learned_asym_std
    else:
        # When batch norm is used, the model currently skips scalar normalization.
        scaled_asym = raw_asym
        print("Batch norm is used, skipping learned mean/std normalization.")
        print("scaled_asym:", scaled_asym.detach().cpu())

    pred = torch.sigmoid(scaled_asym)
    print(f"Final prediction (sigmoid of scaled asymmetry): {pred.detach().cpu()}")

    return torch.stack([1 - pred, pred], dim=1), other_returns, {
        "mean_asymmetry": mean_asymmetry.detach().cpu(),
        "count_list": count_list.detach().cpu(),
        "averaged_asymmetry": raw_asym.detach().cpu(),
        "scaled_asymmetry": scaled_asym.detach().cpu(),
        "views": process_debug,
        "prediction_pos": pred.detach().cpu(),
    }




'''
# --------------------------------------------------
# Load DataFrame + Dataset
# --------------------------------------------------
test_file_name = "../AsymMirai/EMBED_filelist_1.csv"
df = pd.read_csv(test_file_name, sep=",", engine="python")

unique_exams = df["exam_id"].unique()
df = df[df["exam_id"].isin(unique_exams)].reset_index(drop=True)

positive_exams = df.loc[
    (df["years_to_cancer"] >= 0) & (df["years_to_cancer"] < 100),
    "exam_id",
]

df = df[df["exam_id"].isin(positive_exams)].reset_index(drop=True)

# Keep only exams with 4 images.
exam_counts = df.groupby("exam_id").size()
complete_exam_ids = exam_counts[exam_counts == 4].index
df = df[df["exam_id"].isin(complete_exam_ids)].reset_index(drop=True)

# --------------------------------------------------
# Pick one exam with known cancer follow-up for visualization
# --------------------------------------------------
target_eid = 9066255554883320 #8118981875249235 #8071123017949950
exists = target_eid in df["exam_id"].values
print("Exists in final df:", exists)
df = df[df["exam_id"] == target_eid]
print(f"Selected target_eid={target_eid}")
print("Rows for this exam:", len(df))
print(df[["view", "laterality"]])
'''
# --------------------------------------------------
# Load DataFrame
# --------------------------------------------------
import pandas as pd

test_file_name = "../AsymMirai/EMBED_filelist_1.csv"

df = pd.read_csv(
    test_file_name,
    sep=",",
    engine="python",
    dtype={"exam_id": str}
)

PNG_ROOT = Path(
    "/mnt/data/dataset/MammoDataset/EMBED/dicom_to_png_test"
)

df = pd.read_csv("EMBED_filelist_1.csv")

df["file_path"] = df["file_path"].apply(
    lambda path: str(
        PNG_ROOT / Path(str(path)).with_suffix(".png")
    )
)

# Clean exam_id
df["exam_id"] = df["exam_id"].astype(str).str.strip()
print(df.head())


# --------------------------------------------------
# Find out # of unique exams and unique patients
# --------------------------------------------------
# print(df.columns.tolist()) # ['exam_id', 'patient_id', 'laterality', 'view', 'file_path', 'years_to_cancer', 'years_to_last_followup', 'split_group', 'desc', 'spot_mag']

# Count unique exams and patients
unique_exams = df["exam_id"].nunique(dropna=True)
unique_patients = df["patient_id"].nunique(dropna=True)

print(f"Number of exams: {unique_exams:,}")
print(f"Number of patients: {unique_patients:,}")

# --------------------------------------------------
# Select one target exam
# --------------------------------------------------



# 5967853638018160, 1061913895807870 (works, images captured)
# 4110052338550375 (works)
# 2584572689925837 (2 standard views only)
# 2723997856738424 (1 standard view only)
# 7289313670157331 (works, but right images are blank)
# 9351958499869752 (2 sv only)
# 3442226380871349 (works)
# 7546456223567636 (works)
# 1044823759001280 (found, but only 2 standard views)
# 1408943148887890, 8010398258948590, 1000539429266210, 1005700576312070,1007037049373780, 1008723543552350, 
# 1010263103149000,1010772791214320, 1025258129868830, 1029975574426810, 1030295829384500, 1041761355288870, 1046083069895770
# 1059971597968610, 1060023584012930, 1060116397719630, 1064776623849880, 1067793362944150,1068377733205020,
# 1068442694995930     (not found)


target_eid = "5967853638018160"   # <-- change to any target exam_id

df = df[df["exam_id"] == target_eid].reset_index(drop=True)

print(f"Selected target_eid = {target_eid}")
print("Rows before filtering:", len(df))

if len(df) == 0:
    raise ValueError(f"Exam {target_eid} not found.")

print(df[["laterality", "view", "spot_mag"]])

# --------------------------------------------------
# Keep only the four standard views
# --------------------------------------------------
standard_views = {
    ("L", "CC"),
    ("R", "CC"),
    ("L", "MLO"),
    ("R", "MLO"),
}

# Keep only standard views
df = df[
    df[["laterality", "view"]]
      .apply(tuple, axis=1)
      .isin(standard_views)
].copy()

# Prefer non-spot magnification images
df["is_spot_mag"] = df["spot_mag"].notna()

df = (
    df.sort_values(
        by=["laterality", "view", "is_spot_mag"]
    )
    .drop_duplicates(
        subset=["laterality", "view"],
        keep="first"
    )
    .reset_index(drop=True)
)

print("\nFinal images:")
print(df[["laterality", "view", "file_path"]])

assert len(df) == 4, (
    f"Expected 4 standard images, got {len(df)}"
)




batch_size = 1
multiple_pairs_per_exam = False

dataset = MiraiMetadataset( 
    df,
    resizer=resize_and_normalize,
    mode="val",
    align_images=False,
    multiple_pairs_per_exam=multiple_pairs_per_exam,
    remove_labels=True,  # Remove burned-in labels for testing
) 


sample = dataset[0]
# print("type, samples:", type(sample), len(sample))
# for i, s in enumerate(sample):
#     if isinstance(s, torch.Tensor):
#         print(f"Sample {i}: Tensor shape: {s.shape} Tensor value: {s.item() if s.numel() == 1 else 'Tensor with multiple elements'}")
#     else:
#         print(f"Sample {i}: {s}")


dataloader = DataLoader(
    dataset,
    batch_size=batch_size,
    shuffle=False,
    num_workers=0,
)

backbone = extract_mirai_backbone(
    "./snapshots/mgh_mammo_MIRAI_Base_May20_2019.p",
    "layer4_1",
)
print(type(backbone))

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = torch.load(
    "./snapshots/trained_asymmirai.pt",
    map_location=device,
)

model = model.to(device)

# --------------------------------------------------------------
# trained_model = torch.load("./snapshots/trained_asymmirai.pt", map_location=device)

# # To check the attributes of the trained model
# trained_model = torch.load("./snapshots/trained_asymmirai.pt", map_location=device)
# torch.save(trained_model.state_dict(), "./snapshots/asymmirai_weights.p")

# model = LocalizedDifModel(
#     asymmetry_metric=hybrid_asymmetry,
#     embedding_channel=512,
#     embedding_model=backbone,
#     use_stretch=True,
#     train_backbone=False,
#     flexible_asymmetry=True,
#     use_stretch_matrix=False, # match trained model
#     use_bias=True,
# )
# model.load_state_dict(torch.load("./snapshots/asymmirai_weights.p", map_location=device))
# --------------------------------------------------------------

# missing, unexpected = model.load_state_dict(
#     torch.load("./snapshots/asymmirai_weights.p", map_location=device),
#     strict=False,
# )
# print("missing:", missing) # missing: []
# print("unexpected:", unexpected) # unexpected: []

# for name in [
#     "alignment_space",
#     "flexible_asymmetry",
#     "topk_for_heatmap",
#     "use_bn",
#     "use_stretch",
#     "use_stretch_matrix",
#     "latent_h",
#     "latent_w",
# ]:
#     print(name, "=", getattr(trained_model, name, "MISSING"))

# for name in [
#     "alignment_space",
#     "flexible_asymmetry",
#     "topk_for_heatmap",
#     "use_bn",
#     "use_stretch",l
#     "use_stretch_matrix",
#     "latent_h",
#     "latent_w",
# ]:
#     print(name, "=", getattr(model, name, "MISSING"))


model.eval()

os.makedirs("./preds", exist_ok=True)

predictions_for_epoch_pos = []
predictions_for_epoch_neg = []
eids_for_epoch = []

y_argmins_mlo_for_epoch = []
x_argmins_mlo_for_epoch = []
y_argmins_cc_for_epoch = []
x_argmins_cc_for_epoch = []

correct_count = 0
num_samples = 0

with torch.no_grad():
    for index, batch in enumerate(dataloader):
        (
            eid,
            label,
            l_cc_img,
            l_cc_path,
            r_cc_img,
            r_cc_path,
            l_mlo_img,
            l_mlo_path,
            r_mlo_img,
            r_mlo_path,
        ) = batch

        print(f"sample: {index}, eid: {eid}, label: {label.item()}")

        # # Visualize and save the images for the selected exam
        # import matplotlib.pyplot as plt
        # import os

        # os.makedirs("saved_images", exist_ok=True)

        # eid_value = eid[0] if hasattr(eid, "__len__") else eid

        # images = {
        #     "L_CC": l_cc_img[0],
        #     "R_CC": r_cc_img[0],
        #     "L_MLO": l_mlo_img[0],
        #     "R_MLO": r_mlo_img[0],
        # }

        # for view_name, img in images.items():

        #     img = img.cpu()

        #     # Normalize for visualization
        #     img_vis = (img - img.min()) / (img.max() - img.min() + 1e-8)
        #     H, W = img.shape[1], img.shape[2]

        #     fig, ax = plt.subplots(figsize=(10, 8))
        #     ax.imshow(img_vis.permute(1, 2, 0))
        #     ax.axis("off")
        #     ax.set_title(
        #         f"EID: {eid_value} | {view_name} | Size: {H}x{W}",
        #         fontsize=14,
        #         fontweight="bold"
        #     )
        #     save_path = f"saved_images/1_{view_name}_{eid_value}.png"
        #     plt.savefig(
        #         save_path,
        #         bbox_inches="tight",
        #         pad_inches=0.1,
        #         dpi=200
        #     )
        #     plt.close()
        #     print(f"Images in Sample {index} Saved: {save_path}")

        l_cc_img = l_cc_img.to(device)
        r_cc_img = r_cc_img.to(device)
        l_mlo_img = l_mlo_img.to(device)
        r_mlo_img = r_mlo_img.to(device)
        label = label.to(device)

        output, other, process = run_localized_asymmetry_process(
            model,
            eid[0] if hasattr(eid, "__len__") else eid,
            l_cc_img,
            r_cc_img,
            l_mlo_img,
            r_mlo_img,
            device,
        )

# return torch.stack([1 - pred, pred], dim=1), other_returns, {"mean_asymmetry": mean_asymmetry.detach().cpu(),
#    "count_list": count_list.detach().cpu(),
#    "averaged_asymmetry": raw_asym.detach().cpu(),
#    "scaled_asymmetry": scaled_asym.detach().cpu(),
#    "views": process_debug,
#    "prediction_pos": pred.detach().cpu(),}

        print(f"Prediction for sample {index}: {process['prediction_pos'].detach().cpu().numpy()}")
        print(f"Output shape: {output.shape}, Output: {output}")
        print(f"Mean asymmetry before averaging: {process['mean_asymmetry']}")
        print(f"Averaged asymmetry: {process['averaged_asymmetry']}")
        print(f"Scaled asymmetry: {process['scaled_asymmetry']}")
        for view_debug in process["views"]:
            print(
                f"{view_debug['view']} process: "
                f"left_embedding={view_debug['left_embedding_shape']}, "
                f"right_embedding={view_debug['right_embedding_shape']}, "
                f"raw_asymmetry={view_debug['raw_asymmetry']}, "
                f"heatmap_shape={view_debug['heatmap_shape']}, "
                f"y_argmin={view_debug['y_argmin']}, "
                f"x_argmin={view_debug['x_argmin']}"
            )


        preds = torch.argmax(output, dim=1)

        predictions_for_epoch_neg += output[:, 0].cpu().numpy().tolist()
        predictions_for_epoch_pos += output[:, 1].cpu().numpy().tolist()

        if torch.is_tensor(eid):
            eids_for_epoch += eid.cpu().numpy().tolist()
        else:
            eids_for_epoch += list(eid)

        # other[0] = CC, other[1] = MLO.
        y_argmins_cc_for_epoch += other[0]["y_argmin"].cpu().numpy().tolist()
        x_argmins_cc_for_epoch += other[0]["x_argmin"].cpu().numpy().tolist()

        y_argmins_mlo_for_epoch += other[1]["y_argmin"].cpu().numpy().tolist()
        x_argmins_mlo_for_epoch += other[1]["x_argmin"].cpu().numpy().tolist()

        correct_count += (preds == label).sum().item()
        num_samples += label.shape[0]
final_preds = pd.DataFrame(
    {
        "exam_id": eids_for_epoch,
        "prediction_neg": predictions_for_epoch_neg,
        "prediction_pos": predictions_for_epoch_pos,
        "y_argmin_cc": y_argmins_cc_for_epoch,
        "x_argmin_cc": x_argmins_cc_for_epoch,
        "y_argmin_mlo": y_argmins_mlo_for_epoch,
        "x_argmin_mlo": x_argmins_mlo_for_epoch,
    }
)

final_preds.to_csv("./preds/validation_predictions.csv", index=False)

if num_samples > 0:
    print(f"Total samples: {num_samples}")
    print(f"Correct predictions: {correct_count}")
    print(f"Accuracy: {correct_count / num_samples:.4f}")

# Visualize the selected exam with 0 <= years_to_cancer < 100.
final_res = highlight_asym(
    asym_risk_df=final_preds,
    original_data=df,
    target_exam=target_eid,
    given_full_eid=True,
    model=model,
    overlay_heatmap=True,
    align=False, # True to align images for visualization, False to use original images
    use_crop=False, # True to use GT available ROI for visualization, False to use final images consistently for unbiased inference
)

print("Final visualization result:", final_res)
