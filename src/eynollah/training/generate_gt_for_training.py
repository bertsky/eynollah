import json
import os
from pathlib import Path
from itertools import combinations
from PIL import Image, ImageDraw, ImageFont

from tqdm import tqdm
import cv2
import numpy as np
import click

from eynollah.utils.font import get_font
from eynollah.utils.contour import find_new_features_of_contours
from eynollah.utils.resize import resize_image

from .gt_gen_utils import (
    filter_contours_area_of_image,
    find_format_of_given_filename_in_dir,
    fit_text_single_line,
    get_images_of_ground_truth,
    get_layout_contours_for_visualization,
    get_textline_contours_and_ocr_text,
    get_textline_contours_for_visualization,
    overlay_layout_on_image,
    read_xml,
    visualize_image_from_contours,
    visualize_image_from_contours_layout
)

@click.group()
def main():
    """
    extract GT data suitable for model training for various tasks
    """

@main.command()
@click.option(
    "--dir_xml",
    "-dx",
    help="input directory of GT PAGE-XML files",
    type=click.Path(exists=True, file_okay=False),
    required=True,
)
@click.option(
    "--dir_images",
    "-di",
    help="input directory of GT image files (only needed for '--printspace' "
    "or scaling configured via 'columns_width'; filename stems should match those in --dir_xml)",
    type=click.Path(exists=True, file_okay=False),
)
@click.option(
    "--dir_out_images",
    "-doi",
    help="output directory for training image files (for printspace cropping or scaling)",
    type=click.Path(file_okay=False),
)
@click.option(
    "--dir_out",
    "-do",
    help="output directory for training label files",
    type=click.Path(file_okay=False),
    required=True,
)
@click.option(
    "--config",
    "-cfg",
    help="config file of preferred layout or use case.",
    type=click.Path(exists=True, dir_okay=False),
)
@click.option(
    "--type_output",
    "-to",
    type=click.Choice(["2d", "3d"]),
    default="2d",
    help="generate labels as [H, W] array pseudo index-color images for training ('2d') "
    "or [H, W, C] array RGB color images for plotting ('3d')",
)
@click.option(
    "--printspace",
    "-ps",
    is_flag=True,
    help="crop pages from annotated PrintSpace or Border to generate labels and images "
    "(will also require -di for so original images so output images are cropped along with labels)",
)
@click.option(
    "--missing-printspace",
    "-mps",
    type=click.Choice(["full", "skip", "project"]),
    default="full",
    help="if -ps is set, what to do in case a PAGE-XML has no PrintSpace or Border annotation: "
    "keep entire page ('full'), ignore file ('skip') or crop artificially from outer hull "
    "of all segments ('project')",
)
def pagexml2label(dir_xml, dir_out, type_output, config, printspace, missing_printspace, dir_images, dir_out_images):
    """
    extract PAGE-XML GT data suitable for model training for segmentation tasks
    """
    if config:
        with open(config) as f:
            config_params = json.load(f)
    else:
        print("passed")
        config_params = None

    xml_files = [ind_xml for ind_xml in os.listdir(dir_xml)
                 if ind_xml.lower().endswith('.xml')]
    get_images_of_ground_truth(xml_files,
                               dir_xml,
                               dir_out,
                               type_output,
                               config,
                               config_params,
                               printspace,
                               missing_printspace,
                               dir_images,
                               dir_out_images
    )
    
@main.command()
@click.option(
    "--dir_imgs",
    "-dis",
    help="directory of images with high resolution.",
    type=click.Path(exists=True, file_okay=False),
)
@click.option(
    "--dir_out_images",
    "-dois",
    help="directory where degraded images will be written.",
    type=click.Path(file_okay=False),
)
@click.option(
    "--dir_out_labels",
    "-dols",
    help="directory where original images will be written as labels.",
    type=click.Path(file_okay=False),
)
@click.option(
    "--scales",
    "-scs",
    help="json dictionary where the scales are written.",
    type=click.Path(exists=True, dir_okay=False),
)
def image_enhancement(dir_imgs, dir_out_images, dir_out_labels, scales):
    """
    extract image GT data suitable for model training for image enhancement tasks
    """
    ls_imgs = os.listdir(dir_imgs)
    with open(scales) as f:
        scale_dict = json.load(f)
    ls_scales = scale_dict['scales']

    for img in tqdm(ls_imgs):
        img_name = img.split('.')[0]
        img_type = img.split('.')[1]
        image = cv2.imread(os.path.join(dir_imgs, img))
        for i, scale in enumerate(ls_scales):
            height_sc = int(image.shape[0]*scale)
            width_sc = int(image.shape[1]*scale)
            
            image_down_scaled = resize_image(image, height_sc, width_sc)
            image_back_to_org_scale = resize_image(image_down_scaled, image.shape[0], image.shape[1])
            
            cv2.imwrite(os.path.join(dir_out_images, img_name+'_'+str(i)+'.'+img_type), image_back_to_org_scale)
            cv2.imwrite(os.path.join(dir_out_labels, img_name+'_'+str(i)+'.'+img_type), image)
    
    
@main.command()
@click.option(
    "--dir_xml",
    "-dx",
    help="directory of GT page-xml files",
    type=click.Path(exists=True, file_okay=False),
)
@click.option(
    "--dir_out_modal_image",
    "-domi",
    help="directory where ground truth images would be written",
    type=click.Path(file_okay=False),
)
@click.option(
    "--dir_out_classes",
    "-docl",
    help="directory where ground truth classes would be written",
    type=click.Path(file_okay=False),
)
@click.option(
    "--input_height",
    "-ih",
    help="input height",
)
@click.option(
    "--input_width",
    "-iw",
    help="input width",
)
@click.option(
    "--min_area_size",
    "-min",
    help="min area size of regions considered for reading order training.",
)
@click.option(
    "--min_area_early",
    "-min_early",
    help="If you have already generated a training dataset using a specific "
    "minimum area value and now wish to create a dataset with a smaller "
    "minimum area value, you can avoid regenerating the previous dataset "
    "by providing the earlier minimum area value. This will ensure that only "
    "the missing data is generated.",
)
def machine_based_reading_order(
        dir_xml,
        dir_out_modal_image,
        dir_out_classes,
        input_height,
        input_width,
        min_area_size,
        min_area_early,
        # for RO model only (i.e. different from EL / FL):
        label_text=1,
        label_head=2,
        label_marg=3,
        label_imgs=4,
        # no drop-capital in RO model, yet
        label_drop=4,
        label_seps=5,
):
    """
    extract PAGE-XML GT data suitable for model training for reading-order task
    """
    xml_files_ind = [ind_xml for ind_xml in os.listdir(dir_xml)
                     if ind_xml.lower().endswith('.xml')]
    input_height = int(input_height)
    input_width = int(input_width)
    #min_area = 0.0001
    min_area = float(min_area_size)
    if min_area_early:
        min_area_early = float(min_area_early)

    indexer_start= 0#55166

    dir_xml = Path(dir_xml)
    dir_out_classes = Path(dir_out_classes)
    dir_out_classes.mkdir(parents=True, exist_ok=True)
    dir_out_modal_image = Path(dir_out_modal_image)
    dir_out_modal_image.mkdir(parents=True, exist_ok=True)
    for ind_xml in tqdm(xml_files_ind):
        indexer = 0
        xml_file = dir_xml / ind_xml

        (_, _, _, f_name,
         id_para, id_head,
         co_para, co_head,
         tot_region_ref,
         x_len, y_len,
         index_tot_regions,
         img_poly) = read_xml(xml_file)

        id_all_text = id_para + id_head
        co_all_text = co_para + co_head
        # FIXME rs: add all the others
        # as in Eynollah.run_order_of_regions_with_model()

        (_, cy_head,
         x_min_head,
         x_max_head,
         y_min_head,
         y_max_head,
         _) = find_new_features_of_contours(co_head)

        img_head = np.zeros((y_len, x_len), dtype=np.uint8)
        for j in range(len(cy_head)):
            # plot thin underscore line below heading for context
            img_head[int(y_max_head[j]): int(y_max_head[j]) + 12,
                     int(x_min_head[j]): int(x_max_head[j])] = 1

        try:
            texts_corr_order_index_int  = [
                int(index_tot_regions[tot_region_ref.index(id_)])
                for id_ in id_all_text]
        except ValueError as e:
            print("incomplete ReadingOrder in", xml_file, "- skipping:", str(e))
            continue

        co_all_text, texts_corr_order_index_int, keep_early = \
            filter_contours_area_of_image(
                img_poly, co_all_text, texts_corr_order_index_int,
                1.0, min_area, min_area_early)

        # TODO: share encoding with Eynollah.run_order_of_regions_with_model
        if len(id_all_text):
            labels_con = np.zeros((y_len, x_len, len(id_all_text)), dtype=np.uint8)
            for i, cont in enumerate(co_all_text):
                img_label = np.zeros((y_len, x_len), dtype=np.uint8)
                cv2.fillPoly(img_label, pts=[cont], color=1)
                labels_con[:, :, i] = img_label
            labels_con[img_poly == label_seps] = 2
            labels_con[img_head == 1] = 3
            labels_con = resize_image(labels_con, input_height, input_width)
        else:
            labels_con = np.zeros((input_height, input_width, 0), dtype=np.uint8)
        img_poly = resize_image(img_poly, input_height, input_width)
        
        pairs = combinations(range(len(texts_corr_order_index_int)), 2)
        for i, j in pairs:
            if not keep_early[i] or not keep_early[j]:
                continue

            final_image = np.zeros((input_height, input_width, 3), dtype=np.uint8)
            final_f_name = f_name + '_' + str(indexer + indexer_start)
            if min_area_early:
                final_f_name += '_missed'

            if (texts_corr_order_index_int[i] <
                texts_corr_order_index_int[j]):
                class_type = 1
            else:
                class_type = 0

            final_image[:, :, 0] = labels_con[:, :, i]
            final_image[:, :, 1] = img_poly
            final_image[:, :, 2] = labels_con[:, :, j]

            np.save(dir_out_classes / (final_f_name + '.npy'), class_type)
            cv2.imwrite(dir_out_modal_image / (final_f_name + '.png'), final_image)
            indexer += 1

@main.command()
@click.option(
    "--xml_file",
    "-xml",
    help="xml filename",
    type=click.Path(exists=True, dir_okay=False),
)
@click.option(
    "--dir_xml",
    "-dx",
    help="directory of GT page-xml files",
    type=click.Path(exists=True, file_okay=False),
)
@click.option(
    "--dir_imgs",
    "-di",
    help="directory of corresponding image files",
    type=click.Path(exists=True, file_okay=False),
)
@click.option(
    "--dir_out",
    "-o",
    help="directory where plots will be written",
    type=click.Path(file_okay=False),
)
def visualize_reading_order(xml_file, dir_xml, dir_out, dir_imgs):
    assert xml_file or dir_xml, "A single xml file -xml or a dir of xml files -dx is required not both of them"

    if dir_xml:
        xml_files_ind = [ind_xml for ind_xml in os.listdir(dir_xml)
                         if ind_xml.lower().endswith('.xml')]
        dir_xml = Path(dir_xml)
    else:
        xml_files_ind = [xml_file]
        
    indexer_start= 0#55166
    #min_area = 0.0001

    dir_out = Path(dir_out)
    dir_out.mkdir(parents=True, exist_ok=True)
    if dir_imgs:
        dir_imgs = Path(dir_imgs)
    for ind_xml in tqdm(xml_files_ind):
        if dir_xml:
            xml_file = dir_xml / ind_xml
        else:
            xml_file = Path(ind_xml)
        #print(xml_file.stem, 'f_name')

        (_, _, _, f_name,
         id_para, id_head,
         co_para, co_head,
         tot_region_ref,
         x_len, y_len,
         index_tot_regions,
         img_poly) = read_xml(xml_file)

        id_all_text = id_para + id_head
        co_all_text = co_para + co_head

        (cx_all,
         cy_all,
         x_min_all,
         x_max_all,
         y_min_all,
         y_max_all,
         _) = find_new_features_of_contours(co_all_text)

        texts_corr_order_index  = [int(index_tot_regions[tot_region_ref.index(id_)])
                                   for id_ in id_all_text]
        #texts_corr_order_index_int = [int(x) for x in texts_corr_order_index]
        #cx_ordered = np.array(cx_all)[np.array(texts_corr_order_index)]
        #cx_ordered = cx_ordered.astype(np.int32)

        cx_ordered = np.array(cx_all)[texts_corr_order_index]
        cy_ordered = np.array(cy_all)[texts_corr_order_index]

        color = (0, 0, 255)
        thickness = 20
        layout = np.zeros((y_len, x_len), dtype=np.uint8)
        if len(co_all_text):
            cv2.fillPoly(layout, pts=co_all_text, color=1)

        try:
            img_file_name_with_format = find_format_of_given_filename_in_dir(dir_imgs, f_name)
            img = cv2.imread(dir_imgs / img_file_name_with_format)
        except:
            img = np.zeros((y_len, x_len, 3), dtype=np.uint8)

        overlayed = overlay_layout_on_image(layout, img,
                                            cx_ordered, cy_ordered, color, thickness)
        cv2.imwrite(dir_out / (f_name + '.png'), overlayed)

    
@main.command()
@click.option(
    "--xml_file",
    "-xml",
    help="xml filename",
    type=click.Path(exists=True, dir_okay=False),
)
@click.option(
    "--dir_xml",
    "-dx",
    help="directory of GT page-xml files",
    type=click.Path(exists=True, file_okay=False),
)
@click.option(
    "--dir_imgs",
    "-di",
    help="directory of corresponding image files",
    type=click.Path(exists=True, file_okay=False),
)
@click.option(
    "--dir_out",
    "-o",
    help="directory where plots will be written",
    type=click.Path(file_okay=False),
)
def visualize_textline_segmentation(xml_file, dir_xml, dir_out, dir_imgs):
    assert xml_file or dir_xml, "A single xml file -xml or a dir of xml files -dx is required not both of them"
    if dir_xml:
        xml_files_ind = [ind_xml for ind_xml in os.listdir(dir_xml)
                         if ind_xml.lower().endswith('.xml')]
        dir_xml = Path(dir_xml)
    else:
        xml_files_ind = [xml_file]
        
    dir_out = Path(dir_out)
    dir_out.mkdir(parents=True, exist_ok=True)
    if dir_imgs:
        dir_imgs = Path(dir_imgs)
    for ind_xml in tqdm(xml_files_ind):
        xml_file = dir_xml / ind_xml
        f_name = xml_file.stem
        
        try:
            img_file_name_with_format = find_format_of_given_filename_in_dir(dir_imgs, f_name)
            img = cv2.imread(dir_imgs / img_file_name_with_format)
                
            co_textlines, y_len, x_len = get_textline_contours_for_visualization(xml_file)
            
            added_image = visualize_image_from_contours(co_textlines, img)
            
            cv2.imwrite(dir_out / (f_name + '.png'), added_image)
        except:
            pass

        
        
@main.command()
@click.option(
    "--xml_file",
    "-xml",
    help="xml filename",
    type=click.Path(exists=True, dir_okay=False),
)
@click.option(
    "--dir_xml",
    "-dx",
    help="directory of GT PAGE-XML files",
    type=click.Path(exists=True, file_okay=False),
)
@click.option(
    "--dir_imgs",
    "-di",
    help="directory of corresponding image files",
    type=click.Path(exists=True, file_okay=False),
)
@click.option(
    "--dir_out",
    "-o",
    help="directory where plots will be written",
    type=click.Path(file_okay=False),
)
def visualize_layout_segmentation(xml_file, dir_xml, dir_out, dir_imgs):
    assert xml_file or dir_xml, "A single xml file -xml or a dir of xml files -dx is required not both of them"
    if dir_xml:
        xml_files_ind = [ind_xml for ind_xml in os.listdir(dir_xml)
                         if ind_xml.lower().endswith('.xml')]
        dir_xml = Path(dir_xml)
    else:
        xml_files_ind = [xml_file]
        
    dir_out = Path(dir_out)
    dir_out.mkdir(parents=True, exist_ok=True)
    if dir_imgs:
        dir_imgs = Path(dir_imgs)
    for ind_xml in tqdm(xml_files_ind):
        if dir_xml:
            xml_file = dir_xml / ind_xml
        else:
            xml_file = Path(ind_xml)
        f_name = xml_file.stem
        #print(f_name, 'f_name')
        
        try:
            img_file_name_with_format = find_format_of_given_filename_in_dir(dir_imgs, f_name)
            img = cv2.imread(dir_imgs / img_file_name_with_format)
                
            (co_text, co_graphic,
             co_sep, co_img, co_tab, co_map,
             co_music, co_noise,
             y_len, x_len) = get_layout_contours_for_visualization(xml_file)
            
            added_image = visualize_image_from_contours_layout(
                co_text['paragraph'], co_text['header'] + co_text['heading'],
                co_text['drop-capital'],
                co_sep, co_img,
                co_text['marginalia'],
                co_tab, co_map,
                co_music,
                # rs: noise?
                img)

            cv2.imwrite(dir_out / (f_name + '.png'), added_image)
        except:
            pass




@main.command()
@click.option(
    "--xml_file",
    "-xml",
    help="xml filename",
    type=click.Path(exists=True, dir_okay=False),
)
@click.option(
    "--dir_xml",
    "-dx",
    help="directory of GT page-xml files",
    type=click.Path(exists=True, file_okay=False),
)
@click.option(
    "--dir_out",
    "-o",
    help="directory where plots will be written",
    type=click.Path(file_okay=False),
)
def visualize_ocr_text(xml_file, dir_xml, dir_out):
    assert xml_file or dir_xml, "A single xml file -xml or a dir of xml files -dx is required not both of them"
    if dir_xml:
        xml_files_ind = [ind_xml for ind_xml in os.listdir(dir_xml)
                         if ind_xml.lower().endswith('.xml')]
        dir_xml = Path(dir_xml)
    else:
        xml_files_ind = [xml_file]
        
    ###font_path = "Charis-7.000/Charis-Regular.ttf"  # Make sure this file exists!
    font = get_font(font_size=40)#ImageFont.truetype(font_path, 40)
        
    dir_out = Path(dir_out)
    dir_out.mkdir(parents=True, exist_ok=True)
    for ind_xml in tqdm(xml_files_ind):
        if dir_xml:
            xml_file = dir_xml / ind_xml
        else:
            xml_file = Path(ind_xml)
        f_name = xml_file.stem
        #print(f_name, 'f_name')

        co_textlines, y_len, x_len, ocr_texts = get_textline_contours_and_ocr_text(xml_file)
    
        image_text = Image.new("RGB", (x_len, y_len), "white")
        draw = ImageDraw.Draw(image_text)

        for index, cont in enumerate(co_textlines):
            x, y, w, h = cv2.boundingRect(cont)
            if ocr_texts[index]:
                is_vertical = h > 2 * w  # Check orientation
                font = fit_text_single_line(draw, ocr_texts[index], w, int(h*0.4) )

                if is_vertical:
                    vertical_font = fit_text_single_line(draw, ocr_texts[index], h, int(w * 0.8))

                    # Note: dimensions are swapped
                    text_img = Image.new("RGBA", (h, w), (255, 255, 255, 0))
                    text_draw = ImageDraw.Draw(text_img)
                    text_draw.text((0, 0), ocr_texts[index], font=vertical_font, fill="black")

                    # Rotate text image by 90 degrees
                    rotated_text = text_img.rotate(90, expand=1)

                    # Calculate paste position (centered in bbox)
                    paste_x = x + (w - rotated_text.width) // 2
                    paste_y = y + (h - rotated_text.height) // 2

                    # Use rotated image as mask
                    image_text.paste(rotated_text, (paste_x, paste_y), rotated_text)
                else:
                    text_bbox = draw.textbbox((0, 0), ocr_texts[index], font=font)
                    text_width = text_bbox[2] - text_bbox[0]
                    text_height = text_bbox[3] - text_bbox[1]

                    text_x = x + (w - text_width) // 2  # Center horizontally
                    text_y = y + (h - text_height) // 2  # Center vertically

                    # Draw the text
                    draw.text((text_x, text_y), ocr_texts[index], fill="black", font=font)

        image_text.save(dir_out / (f_name + '.png'))
