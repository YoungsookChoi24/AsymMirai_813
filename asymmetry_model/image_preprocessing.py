import cv2
import numpy as np


def remove_burned_in_labels(
    image,
    top_fraction=0.30,
    max_component_fraction=0.01,
):
    """
    Remove small, disconnected foreground components near the top of a
    mammogram while preserving the largest component, assumed to be breast
    tissue.

    Parameters
    ----------
    image:
        A grayscale mammogram, normally a uint16 NumPy array.
    top_fraction:
        Fraction of the image height considered the top annotation region.
    max_component_fraction:
        Maximum connected-component area, as a fraction of the complete
        image, that may be removed.

    Returns
    -------
    A copy of the image with selected components set to zero.
    """
    if image is None or image.size == 0:
        return image

    if image.ndim == 3:
        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY,
        )
    else:
        gray = image

    # Background is expected to be zero after PNG conversion.
    foreground = gray > 0

    number_of_labels, labels, stats, _ = (
        cv2.connectedComponentsWithStats(
            foreground.astype(np.uint8),
            connectivity=8,
        )
    )

    # Label zero represents the background. If no foreground component
    # exists, return the original image.
    if number_of_labels <= 1:
        return image

    # Preserve the largest foreground component, assumed to be the breast.
    component_areas = stats[1:, cv2.CC_STAT_AREA]
    breast_label = 1 + int(np.argmax(component_areas))

    top_limit = int(
        gray.shape[0] * top_fraction
    )
    maximum_component_area = int(
        gray.shape[0]
        * gray.shape[1]
        * max_component_fraction
    )

    removal_mask = np.zeros(
        gray.shape,
        dtype=np.uint8,
    )

    for label_index in range(1, number_of_labels):
        if label_index == breast_label:
            continue

        y = stats[
            label_index,
            cv2.CC_STAT_TOP,
        ]
        height = stats[
            label_index,
            cv2.CC_STAT_HEIGHT,
        ]
        area = stats[
            label_index,
            cv2.CC_STAT_AREA,
        ]

        touches_top_region = y < top_limit
        is_small = area <= maximum_component_area
        remains_near_top = (
            y + height
            <= int(
                gray.shape[0]
                * (top_fraction + 0.05)
            )
        )

        if (
            touches_top_region
            and is_small
            and remains_near_top
        ):
            removal_mask[
                labels == label_index
            ] = 1

    if not removal_mask.any():
        return image

    # Slight dilation removes the boundaries around text characters.
    removal_mask = cv2.dilate(
        removal_mask,
        np.ones((3, 3), dtype=np.uint8),
        iterations=1,
    ).astype(bool)

    cleaned_image = image.copy()
    cleaned_image[removal_mask] = 0

    return cleaned_image