"""
Tool to load model and binarize a given image.

    A hybrid CNN-Transformer model for Historical Document Image Binarization.
    Vahid Rezanezhad, Konstantin Baierer, Clemens Neudecker. 2023.
    In Proceedings of the 7th International Workshop on Historical Document Imaging and Processing (HIP'23).
    Association for Computing Machinery, New York, NY, USA, 79–84.
    https://doi.org/10.1145/3604951.3605508

"""

# pyright: reportIndexIssue=false
# pyright: reportCallIssue=false
# pyright: reportArgumentType=false
# pyright: reportPossiblyUnboundVariable=false

from __future__ import annotations
import os
import logging
from pathlib import Path 

import numpy as np
import cv2

from .eynollah import Eynollah
from .model_zoo import EynollahModelZoo
from .utils.resize import resize_image
from .utils.tiling import do_prediction
from .utils import is_image_filename

class Binarizer(Eynollah):

    def __init__(
            self,
            *,
            model_zoo: EynollahModelZoo,
            logger: logging.Logger | None = None,
            device: str = '',
    ):
        super().__init__(
            model_zoo=model_zoo,
            device=device,
            logger=logger or logging.getLogger('eynollah.binarization'),
        )

    def setup_models(self, device=''):
        loadable = ['binarization',
                    # needed for adequate resizing:
                    'page',
                    'col_classifier']
        self.model_zoo.load_models(*loadable, device=device)
        for model in loadable:
            self.logger.debug("model %s has input shape %s", model,
                              self.model_zoo.get(model).input_shape)

    def run(self,
            image=None,
            image_filename=None,
            output=None,
            use_patches=False,
            dir_in=None,
            overwrite=False
    ):
        """
        Binarize the scanned images
        """
        if dir_in:
            ls_imgs = [(os.path.join(dir_in, image_filename),
                        os.path.join(output, Path(image_filename).stem + '.png'))
                       for image_filename in filter(is_image_filename,
                                                    os.listdir(dir_in))]
        elif image_filename:
            ls_imgs = [(image_filename, output)]
        else:
            raise ValueError("run requires either a single image filename or a directory")

        for img_filename, output_filename in ls_imgs:
            self.logger.info(img_filename)

            if os.path.exists(output_filename):
                if overwrite:
                    self.logger.warning("will overwrite existing output file '%s'", output_filename)
                else:
                    self.logger.warning("will skip input for existing output file '%s'", output_filename)
                    continue

            img_res = self.run_single(img_filename,
                                      use_patches=use_patches)

            cv2.imwrite(output_filename, img_res)
            self.logger.info("output filename: '%s'", output_filename)

    def run_single(self,
                   img_filename: str,
                   img_pil=None,
                   use_patches: bool = False,
    ):
        image = self.cache_images(image_filename=img_filename, image_pil=img_pil)
        img = self.imread(image)
        height, width, _ = img.shape
        if use_patches:
            # allow resizing relative to number of columns
            # (because zooming too little or too much compared
            #  to training will impair predictive power, despite
            #  scale augmentation; esp. for extreme resolutions)
            _, _, is_resized = self.resize_and_enhance_image_with_column_classifier(image)
            img = image['img_res']
        img_bin = do_prediction(img, self.model_zoo.get("binarization"),
                                patches=use_patches,
                                logger=self.logger,
                                n_batch_inference=5)
        if use_patches and is_resized:
            img_bin = resize_image(img_bin, height, width)
        img_bin = 255 * (img_bin == 0).astype(np.uint8)
        #img_bin = np.repeat(img_bin[:, :, np.newaxis], 3, axis=2).astype(np.uint8)
        return img_bin

    # overwrite: much more conservative than for layout
    def calculate_width_height_by_columns_1_2(self, img, num_col, conf_col, width_early):
        self.logger.debug("enter calculate_width_height_by_columns")
        if num_col == 1:
            img_w_new = min(3000, max(1000, width_early))
        else:
            img_w_new = min(4500, max(1500, width_early))
        img_h_new = img_w_new * img.shape[0] // img.shape[1]
        if conf_col < 0.9 and (
                # don't downsample if unconfident
                img_w_new < width_early
                or
                # don't upsample if unconfident
                img_h_new > 8000):
            return img, False
        return resize_image(img, img_h_new, img_w_new), True

    # overwrite: much more conservative than for layout
    def calculate_width_height_by_columns(self, img, num_col, conf_col, width_early):
        self.logger.debug("enter calculate_width_height_by_columns")
        if num_col == 1:
            img_w_new = min(3000, max(1000, width_early))
        elif num_col == 2:
            img_w_new = min(4500, max(1500, width_early))
        elif num_col == 3:
            img_w_new = min(5000, max(2000, width_early))
        elif num_col == 4:
            img_w_new = min(5500, max(2500, width_early))
        elif num_col == 5:
            img_w_new = min(6000, max(3000, width_early))
        else:
            # no upper bound here (actual resolution could be very large)
            img_w_new = max(3500, width_early)
        img_h_new = img_w_new * img.shape[0] // img.shape[1]
        if conf_col < 0.9 and (
                # don't downsample if unconfident
                img_w_new < width_early
                or
                # don't upsample if unconfident
                img_h_new > 8000):
            return img, False
        return resize_image(img, img_h_new, img_w_new), True
