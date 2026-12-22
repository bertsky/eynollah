import os
import numpy as np
import warnings
from lxml import etree as ET
from tqdm import tqdm
import cv2
from pathlib import Path
from PIL import ImageFont
from ocrd_utils import bbox_from_points, polygon_from_points

from eynollah.utils.font import get_font
from eynollah.utils.resize import resize_image
from eynollah.utils.contour import return_contours_of_class

KERNEL = np.ones((5, 5), np.uint8)
NS = { 'pc': 'http://schema.primaresearch.org/PAGE/gts/pagecontent/2019-07-15'
}
ALL_DEFINED_TEXTREGION_TYPES = [
    "TOC-entry",
    "caption",
    "catch-word",
    "credit",
    "drop-capital",
    "endnote",
    "footer",
    "footnote",
    "footnote-continued",
    "header",
    "heading",
    "list-label",
    "marginalia",
    "page-number",
    "paragraph",
    "signature-mark",
    "other",
]
ALL_DEFINED_GRAPHIC_TYPES = [
    "barcode",
    "decoration",
    "frame",
    "handwritten-annotation",
    "letterhead",
    "logo",
    "paper-grow",
    "punch-hole",
    "signature",
    "stamp",
    "other",
]

with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    
    
def visualize_image_from_contours_layout(
        co_para,
        co_head,
        co_drop,
        co_seps,
        co_imgs,
        co_marg,
        co_tabs,
        co_maps,
        co_musi,
        img,
):
    alpha = 0.5
    img_new = np.ones(img.shape, dtype=np.uint8) * 255

    col_head = (173, 216, 230)
    col_drop = (0, 191, 255)
    col_para = (0, 0, 139) # Lighter gray for the filled area
    col_art = (143, 216, 200) #(0, 0, 255)  # Dark gray for the boundary
    col_imgs = (0, 100, 0)
    col_seps = (255, 0, 0)
    col_marg = (106, 90, 205)
    col_tabs = (0, 90, 205)
    col_maps = (90, 90, 205)
    col_musi = (90, 90, 0)

    # Fill the contours
    if len(co_imgs):
        cv2.drawContours(img_new, co_imgs, -1, col_imgs, thickness=cv2.FILLED)
    if len(co_seps):
        cv2.drawContours(img_new, co_seps, -1, col_seps, thickness=cv2.FILLED)
    if len(co_head):
        cv2.drawContours(img_new, co_head, -1, col_head, thickness=cv2.FILLED)
    if len(co_para):
        cv2.drawContours(img_new, co_para, -1, col_para, thickness=cv2.FILLED)
        # Draw the boundary
        cv2.drawContours(img_new, co_para, -1, col_art, thickness=1)
        # rs: why no boundary for the other text subtypes?
    if len(co_drop):
        cv2.drawContours(img_new, co_drop, -1, col_drop, thickness=cv2.FILLED)
    if len(co_marg):
        cv2.drawContours(img_new, co_marg, -1, col_marg, thickness=cv2.FILLED)
    if len(co_tabs):
        cv2.drawContours(img_new, co_tabs, -1, col_tabs, thickness=cv2.FILLED)
    if len(co_maps):
        cv2.drawContours(img_new, co_maps, -1, col_maps, thickness=cv2.FILLED)
    if len(co_musi):
        cv2.drawContours(img_new, co_musi, -1, col_musi, thickness=cv2.FILLED)

    img_final = cv2.cvtColor(img_new, cv2.COLOR_BGR2RGB)

    added_image = cv2.addWeighted(img, alpha, img_final, 1 - alpha, 0)
    return added_image

def visualize_image_from_contours(contours, img):
    alpha = 0.5
    img_new = np.ones(img.shape, dtype=np.uint8) * 255
    
    boundary_color = (0, 0, 255)  # Dark gray for the boundary
    fill_color = (173, 216, 230)   # Lighter gray for the filled area

    # Fill the contour
    cv2.drawContours(img_new, contours, -1, fill_color, thickness=cv2.FILLED)
    # Draw the boundary
    cv2.drawContours(img_new, contours, -1, boundary_color, thickness=1)
    
    img_final = cv2.cvtColor(img_new, cv2.COLOR_BGR2RGB)
    
    added_image = cv2.addWeighted(img, alpha, img_final, 1 - alpha, 0)
    return added_image

def filter_contours_area_of_image(image, contours, order_index, max_area, min_area, min_early=None):
    contours_new = []
    order_index_new = []
    keep_contours = []
    for jv, cont in enumerate(contours):
        if len(cont) < 3:  # A polygon cannot have less than 3 points
            continue
        area = cv2.contourArea(cont)
        if (area >= min_area * np.prod(image.shape) and
            area <= max_area * np.prod(image.shape)):
            contours_new.append(cont)
            order_index_new.append(order_index[jv])
            if (min_early is None or
                area < min_early * np.prod(image.shape)):
                keep_contours.append(1)
            else:
                keep_contours.append(0)

    return contours_new, order_index_new, keep_contours

def update_region_contours(
        co_text,
        img_boundary,
        erosion_rate,
        dilation_rate,
        y_len,
        x_len,
        dilation_early=None,
        erosion_early=None,
):
    """apply artificial boundary class augmentation for given contours

    erode each contour, then dilate again (by larger amount)

    as side effect on the given (preexisting) boundary image,
    plot the difference between both as label 1 (i.e. the margin
    around each original contour, assuming dilation was larger
    than erosion)

    finally, return only the eroded contours
    """
    co_text_eroded = []
    for con in co_text:
        img_boundary_in = np.zeros((y_len, x_len), dtype=np.uint8)
        cv2.fillPoly(img_boundary_in, pts=[con], color=1)

        if dilation_early:
            img_boundary_in = cv2.dilate(img_boundary_in, KERNEL, iterations=dilation_early)
        if erosion_early:
            img_boundary_in = cv2.erode(img_boundary_in, KERNEL, iterations=erosion_early)

        #img_boundary_in = cv2.erode(img_boundary_in, KERNEL, iterations=7)#asiatica
        if erosion_rate > 0:
            img_boundary_in = cv2.erode(img_boundary_in, KERNEL, iterations=erosion_rate)

        con_eroded = return_contours_of_class(img_boundary_in, 1)
        if len(con_eroded):
            largest = np.argmax(list(map(cv2.contourArea, con_eroded)))
            co_text_eroded.append(con_eroded[largest])
        else:
            co_text_eroded.append(con)

        img_boundary_in_dilated = cv2.dilate(img_boundary_in, KERNEL, iterations=dilation_rate)
        #img_boundary_in_dilated = cv2.dilate(img_boundary_in, KERNEL, iterations=5)

        boundary = img_boundary_in_dilated - img_boundary_in
        img_boundary[boundary == 1] = 1

    return co_text_eroded

def find_coords_cont(node, link):
    """find the Coords subelement on a PAGE-XML segment, and retrieve its points as OpenCV contour"""
    coords = node.find(link + 'Coords')
    if coords is None:
        return None
    # check the format of coords
    if coords.attrib and 'points' in coords.attrib:
        p_h = np.array(
            polygon_from_points(coords.attrib['points']))[:, np.newaxis]
        return p_h.astype(int)
    if len(points := list(coords.iterchildren(link + 'Point'))):
        # old syntax
        p_h = np.array(
            [(int(pp.attrib['x']), int(pp.attrib['y']))
             for pp in points])[:, np.newaxis]
        return p_h.astype(int)
    return None

def get_textline_contours_for_visualization(xml_file):
    tree1 = ET.parse(xml_file, parser=ET.XMLParser(encoding='utf-8'))
    root1 = tree1.getroot()
    link = root1.tag.split('}')[0] + '}'

    page = root1.find(link + 'Page')
    y_len = int(page.attrib['imageHeight'])
    x_len = int(page.attrib['imageWidth'])

    co_use_case = []
    for node in root1.iter(link + 'TextLine'):
        if (p_h := find_coords_cont(node)) is None:
            continue
        co_use_case.append(p_h)

    return co_use_case, y_len, x_len


def get_textline_contours_and_ocr_text(xml_file):
    tree1 = ET.parse(xml_file, parser=ET.XMLParser(encoding='utf-8'))
    root1 = tree1.getroot()
    link = root1.tag.split('}')[0] + '}'

    page = root1.find(link + 'Page')
    y_len = int(page.attrib['imageHeight'])
    x_len = int(page.attrib['imageWidth'])
        
    co_use_case = []
    ocr_textlines = []

    for node in root1.iter():
        if not node.tag.endswith('}TextLine'):
            continue
        if (p_h := find_coords_cont(node, link)) is None:
            continue
        ocr_text = ''
        for vv in node.iter(link + 'TextEquiv'):
            for nn in vv.iter(link + 'Unicode'):
                ocr_text = nn.text
        co_use_case.append(p_h)
        ocr_textlines.append(ocr_text)

    return co_use_case, y_len, x_len, ocr_textlines

def fit_text_single_line(draw, text, max_width, max_height):
    initial_font_size = 50
    font_size = initial_font_size
    while font_size > 10:  # Minimum font size
        font = get_font(font_size=font_size)# ImageFont.truetype(font_path, font_size)
        text_bbox = draw.textbbox((0, 0), text, font=font)  # Get text bounding box
        text_width = text_bbox[2] - text_bbox[0]
        text_height = text_bbox[3] - text_bbox[1]

        if text_width <= max_width and text_height <= max_height:
            return font  # Return the best-fitting font

        font_size -= 2  # Reduce font size and retry

    return get_font(font_size=10)#ImageFont.truetype(font_path, 10)  # Smallest font fallback

def get_layout_contours_for_visualization(xml_file):
    tree1 = ET.parse(xml_file, parser=ET.XMLParser(encoding='utf-8'))
    root1 = tree1.getroot()
    link = root1.tag.split('}')[0] + '}'

    page = root1.find(link + 'Page')
    y_len = int(page.attrib['imageHeight'])
    x_len = int(page.attrib['imageWidth'])

    co_text = {name: [] for name in ALL_DEFINED_TEXTREGION_TYPES}
    co_graphic = {name: [] for name in ALL_DEFINED_GRAPHIC_TYPES}
    co_sep = []
    co_img = []
    co_tab = []
    co_map = []
    co_mus = []
    co_noi = []

    for node in root1.iter():
        if not node.tag.endswith('Region'):
            continue
        if (p_h := find_coords_cont(node, link)) is None:
            continue
        if node.tag.endswith('}TextRegion'):
            subtype = 'paragraph'
            if node.attrib and 'type' in node.attrib:
                subtype = node.attrib.get('type', 'paragraph')
                if subtype not in ALL_DEFINED_TEXTREGION_TYPES:
                    continue
            co_text[subtype].append(p_h)
        elif node.tag.endswith('}GraphicRegion'):
            subtype = 'decoration'
            if node.attrib and 'type' in node.attrib:
                subtype = node.attrib.get('type', 'decoration')
                if subtype not in ALL_DEFINED_GRAPHIC_TYPES:
                    continue
            co_graphic[subtype].append(p_h)
        elif node.tag.endswith('}ImageRegion'):
            co_img.append(p_h)
        elif node.tag.endswith('}SeparatorRegion'):
            co_sep.append(p_h)
        elif node.tag.endswith('}TableRegion'):
            co_tab.append(p_h)
        elif node.tag.endswith('}MapRegion'):
            co_map.append(p_h)
        elif node.tag.endswith('}MusicRegion'):
            co_mus.append(p_h)
        elif node.tag.endswith('}NoiseRegion'):
            co_noi.append(p_h)

    return co_text, co_graphic, co_sep, co_img, co_tab, co_map, co_mus, co_noi, y_len, x_len
    
def get_images_of_ground_truth(
        gt_list,
        dir_in,
        output_dir,
        output_type,
        config_file,
        config_params,
        printspace,
        missing_printspace,
        dir_images,
        dir_out_images
):
    """
    Reading the page xml files and write the ground truth images into given output directory.
    """
    ## to do: add footnote to text regions
    
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if dir_images:
        ls_org_imgs = {os.path.splitext(item)[0]: item
                       for item in os.listdir(dir_images)
                       if not item.endswith('.xml')}
        dir_images = Path(dir_images)
        dir_out_images = Path(dir_out_images)
        dir_out_images.mkdir(parents=True, exist_ok=True)

    parser = ET.XMLParser(encoding='utf-8')
    def get_image(gt):
        xml_file = os.path.join(dir_in, gt)
        tree1 = ET.parse(xml_file, parser=parser)
        root1 = tree1.getroot()
        link = root1.tag.split('}')[0] + '}'

        page = root1.find(link + 'Page')
        y_len = int(page.attrib['imageHeight'])
        x_len = int(page.attrib['imageWidth'])
            
        if 'columns_width' in config_params:
            columns_width_dict = config_params['columns_width']
            # FIXME: look in /Page/@custom as well
            metadata_element = root1.find(link+'Metadata')
            num_col = None
            for child in metadata_element:
                if child.tag.endswith('}Comments') and 'num_col' in child.text:
                    num_col = int(child.text.split('num_col')[1])
            if num_col:
                x_new = columns_width_dict[str(num_col)]
                y_new = int ( x_new * (y_len / float(x_len)) )

        if printspace or "printspace_as_class_in_layout" in config_params:
            ps = (root1.xpath('/pc:PcGts/pc:Page/pc:Border', namespaces=NS) +
                  root1.xpath('/pc:PcGts/pc:Page/pc:PrintSpace', namespaces=NS))
            coords = root1.xpath('//pc:Coords/@points', namespaces=NS)
            if len(ps):
                points = ps[0].find('pc:Coords', NS).get('points')
                ps_bbox = bbox_from_points(points)
            elif missing_printspace == 'skip':
                tqdm.write(f"{gt} has no Border or PrintSpace - skipping file")
                return
            elif missing_printspace == 'project' and len(coords):
                tqdm.write(f"{gt} has no Border or PrintSpace - projecting hull of segments")
                bboxes = list(map(bbox_from_points, coords))
                left, top, right, bottom = zip(*bboxes)
                left = max(0, min(left) - 5)
                top = max(0, min(top) - 5)
                right = min(x_len, max(right) + 5)
                bottom = min(y_len, max(bottom) + 5)
                ps_bbox = [left, top, right, bottom]
            else:
                tqdm.write(f"{gt} has no Border or PrintSpace - using full page")
                ps_bbox = [0, 0, None, None]

        if config_file and config_params['use_case'] in (
                'printspace', 'textline', 'word', 'glyph'):

            if "artificial_class_label" in config_params:
                if output_type == '3d':
                    artificial_class_color = (255, 255, 0)
                else:
                    artificial_class_color = config_params['artificial_class_label']
                
            textline_rgb_color = (255, 0, 0)
            textline_label = 1
            if output_type == '3d':
                color = textline_rgb_color
            else:
                color = textline_label
                
            co_use_case = []
            use_case_tag = {'textline': 'TextLine',
                            'word': 'Word',
                            'glyph': 'Glyph',
                            'printspace': 'PrintSpace',
            }[config_params['use_case']]
            for nn in root1.iter(link + use_case_tag):
                if (p_h := find_coords_cont(nn, link)) is None:
                    continue
                co_use_case.append(p_h)

            if "artificial_class_label" in config_params:
                img_boundary = np.zeros((y_len, x_len), dtype=int)
                erosion_rate = 0#1
                dilation_rate = 2
                dilation_early = 0
                erosion_early = 2
                co_use_case = update_region_contours(
                    co_use_case, img_boundary,
                    erosion_rate, dilation_rate,
                    y_len, x_len,
                    dilation_early=dilation_early,
                    erosion_early=erosion_early)

            img = np.zeros((y_len, x_len, 3))
            if len(co_use_case):
                cv2.fillPoly(img, pts=co_use_case, color=color)
            if "artificial_class_label" in config_params:
                ##img_mask = np.copy(img)
                ##img[(img_boundary == 1) & (img_mask[:,:,0]!=1)] = artificial_class_label
                img[img_boundary == 1] = artificial_class_color

            if printspace and config_params['use_case'] != 'printspace':
                img = img[ps_bbox[1]: ps_bbox[3],
                          ps_bbox[0]: ps_bbox[2]]

            if ('columns_width' in config_params and num_col and
                config_params['use_case'] != 'printspace'):
                img = resize_image(img, y_new, x_new)

            xml_file_stem = os.path.splitext(gt)[0]
            cv2.imwrite(output_dir / (xml_file_stem + '.png'), img)
                
            if dir_images:
                org_image_name = ls_org_imgs[xml_file_stem]
                if not org_image_name:
                    tqdm.write(f"image file for XML stem '{xml_file_stem}' is missing")
                    return
                if not os.path.isfile(dir_images / org_image_name):
                    tqdm.write(f"image file for XML stem '{xml_file_stem}' is not readable")
                    return
                img_org = cv2.imread(dir_images / org_image_name)
                
                if printspace and config_params['use_case']!='printspace':
                    img_org = img_org[ps_bbox[1]:ps_bbox[3],
                                      ps_bbox[0]:ps_bbox[2]]
                    
                if ('columns_width' in config_params and num_col and
                    config_params['use_case'] != 'printspace'):
                    img_org = resize_image(img_org, y_new, x_new)
                    
                cv2.imwrite(dir_out_images / org_image_name, img_org)

        elif config_file and config_params['use_case'] == 'layout':
            if "artificial_class_on_boundary" in config_params:
                elements_with_artificial_class = list(config_params['artificial_class_on_boundary'])
                if output_type == '3d':
                    artificial_class_color = (255,255,0)
                else:
                    artificial_class_color = config_params['artificial_class_label']
            
            if "printspace_as_class_in_layout" in config_params:
                if output_type == '3d':
                    printspace_class_color = (125,125,255)
                else:
                    printspace_class_color = config_params['printspace_as_class_in_layout']

            if 'textregions' in config_params:
                types_text = list(config_params['textregions'])
                if 'rest_as_paragraph' in types_text:
                    if 'paragraph' in config_params['textregions']:
                        assert (config_params['textregions']['paragraph'] ==
                                config_params['textregions']['rest_as_paragraph'])
                    else:
                        types_text.append('paragraph')
                        config_params['textregions']['paragraph'] = \
                            config_params['textregions']['rest_as_paragraph']
            else:
                types_text = []

            if 'graphicregions' in config_params:
                types_graphic = list(config_params['graphicregions'])
                if 'rest_as_decoration' in types_graphic:
                    if 'decoration' in config_params['graphicregions']:
                        assert (config_params['graphicregions']['decoration'] ==
                                config_params['graphicregions']['rest_as_decoration'])
                    else:
                        types_graphic.append('decoration')
                        config_params['graphicregions']['decoration'] = \
                            config_params['graphicregions']['rest_as_decoration']
            else:
                types_graphic = []

            labels_rgb_color = [
                (0,0,0),
                (255,0,0),
                (255,125,0),
                (255,0,125),
                (125,255,125),
                (125,125,0),
                (0,125,255),
                (0,125,0),
                (125,125,125),
                (255,0,255),
                (125,0,125),
                (0,255,0),
                (0,0,255),
                (0,255,255),
                (255,125,125),
                (0,125,125),
                (0,255,125),
                (255,125,255),
                (125,255,0),
                (125,255,255),
                (125,125,255)
            ]
            labels_gray = list(range(256)) # as idem mapping
            if output_type == '3d':
                colormap = labels_rgb_color
            else:
                colormap = labels_gray

            co_text = {name: [] for name in ALL_DEFINED_TEXTREGION_TYPES}
            co_graphic = {name: [] for name in ALL_DEFINED_GRAPHIC_TYPES}
            co_sep = []
            co_img = []
            co_tab = []
            co_map = []
            co_mus = []
            co_noi = []
            for node in root1.iter():
                if not node.tag.endswith('Region'):
                    continue
                if (p_h := find_coords_cont(node, link)) is None:
                    continue

                if node.tag.endswith('}TextRegion'):
                    if 'textregions' in config_params:
                        subtype = 'paragraph'
                        if node.attrib and 'type' in node.attrib:
                            subtype = node.attrib.get('type', 'paragraph')
                            if subtype not in types_text:
                                if (subtype not in ALL_DEFINED_TEXTREGION_TYPES or
                                    "rest_as_paragraph" not in types_text):
                                    continue
                                subtype = "paragraph"

                        co_text[subtype].append(p_h)
                                    
                elif node.tag.endswith('}GraphicRegion'):
                    if 'graphicregions' in config_params:
                        subtype = 'decoration'
                        if node.attrib and 'type' in node.attrib:
                            subtype = node.attrib.get('type', 'decoration')
                            if subtype not in types_graphic:
                                if (subtype not in ALL_DEFINED_GRAPHIC_TYPES or
                                    "rest_as_decoration" not in types_graphic):
                                    continue
                                subtype = "decoration"

                        co_graphic[subtype].append(p_h)

                elif node.tag.endswith('}ImageRegion'):
                    if 'imageregion' in config_params:
                        co_img.append(p_h)

                elif node.tag.endswith('}SeparatorRegion'):
                    if 'separatorregion' in config_params:
                        co_sep.append(p_h)
            
                elif node.tag.endswith('}TableRegion'):
                    if 'tableregion' in config_params:
                        co_tab.append(p_h)

                elif node.tag.endswith('}MapRegion'):
                    if 'mapregion' in config_params:
                        co_map.append(p_h)

                elif node.tag.endswith('}MusicRegion'):
                    if 'musicregion' in config_params:
                        co_mus.append(p_h)

                elif node.tag.endswith('}NoiseRegion'):
                    if 'noiseregion' in config_params:
                        co_noi.append(p_h)
                            
            if "artificial_class_on_boundary" in config_params:
                img_boundary = np.zeros((y_len, x_len), dtype=int)
                rates = {"paragraph": (2, 4),
                         "drop-capital": (1, 3),
                         "catch-word": (0, 3), # 0, 4
                         "page-number": (0, 3), # 0, 4
                         "header": (1, 4),
                         "heading": (1, 4),
                         "signature-mark": (1, 4),
                         "marginalia": (2, 4),
                         "footnote": (0, 2), # 2, 4
                         "footnote-continued": (0, 2), # 2, 4
                         "tableregion": (0, 3), # 2, 4
                         "mapregion": (0, 3), # 2, 4
                         "musicregion": (0, 3), # 2, 4
                }
                for regtype in set(rates).intersection(
                        elements_with_artificial_class):
                    erosion_rate, dilation_rate = rates[regtype]
                    if regtype in co_text:
                        list_ = co_text[regtype]
                    else:
                        list_ = {
                            "tableregion": co_tab,
                            "mapregion": co_map,
                            "musicregion": co_mus,
                        }[regtype]
                    list_[:] = update_region_contours(
                        list_, img_boundary,
                        erosion_rate, dilation_rate,
                        y_len, x_len)
                for regtype in set(elements_with_artificial_class).difference(
                        rates):
                    tqdm.write(f"no artificial boundary erosion/dilation configured for region sub/type {regtype}")

            img = np.zeros((y_len, x_len, 3), dtype=np.uint8)
            for subtype in types_graphic:
                if (subtype == "rest_as_decoration"
                    or not len(co_graphic[subtype])):
                    continue
                cv2.fillPoly(img, pts=co_graphic[subtype],
                             color=colormap[config_params['graphicregions'][subtype]])
            if len(co_img):
                cv2.fillPoly(img, pts=co_img,
                             color=colormap[config_params['imageregion']])
            if len(co_tab):
                cv2.fillPoly(img, pts=co_tab,
                             color=colormap[config_params['tableregion']])
            if len(co_map):
                cv2.fillPoly(img, pts=co_map,
                             color=colormap[config_params['mapregion']])
            if len(co_mus):
                cv2.fillPoly(img, pts=co_mus,
                             color=colormap[config_params['musicregion']])
            if len(co_noi):
                cv2.fillPoly(img, pts=co_noi,
                             color=colormap[config_params['noiseregion']])
            for subtype in types_text:
                if (subtype == "rest_as_paragraph"
                    or not len(co_text[subtype])):
                    continue
                cv2.fillPoly(img, pts=co_text[subtype],
                             color=colormap[config_params['textregions'][subtype]])

            if "artificial_class_on_boundary" in config_params:
                img[img_boundary == 1] = artificial_class_color

            if len(co_sep):
                cv2.fillPoly(img, pts=co_sep,
                             color=colormap[config_params['separatorregion']])
            if "printspace_as_class_in_layout" in config_params:
                printspace_mask = np.zeros(img.shape[:2], dtype=np.uint8)
                printspace_mask[ps_bbox[1]: ps_bbox[3],
                                ps_bbox[0]: ps_bbox[2]] = 1
                img[printspace_mask == 0] = printspace_class_color

            if printspace:
                img = img[ps_bbox[1]: ps_bbox[3],
                          ps_bbox[0]: ps_bbox[2]]
                
            if 'columns_width' in config_params and num_col:
                img = resize_image(img, y_new, x_new)

            xml_file_stem = os.path.splitext(gt)[0]
            cv2.imwrite(output_dir / (xml_file_stem + '.png'), img)

            if dir_images:
                org_image_name = ls_org_imgs[xml_file_stem]
                if not org_image_name:
                    tqdm.write(f"image file for XML stem '{xml_file_stem}' is missing")
                    return
                if not os.path.isfile(dir_images / org_image_name):
                    tqdm.write(f"image file for XML stem '{xml_file_stem}' is not readable")
                    return
                img_org = cv2.imread(dir_images / org_image_name)

                if printspace:
                    img_org = img_org[ps_bbox[1]: ps_bbox[3],
                                      ps_bbox[0]: ps_bbox[2]]
                    
                if 'columns_width' in config_params and num_col:
                    img_org = resize_image(img_org, y_new, x_new)

                cv2.imwrite(dir_out_images / org_image_name, img_org)

    with tqdm(gt_list) as items:
        for gt in items:
            try:
                get_image(gt)
            except Exception as e:
                tqdm.write(f"Failed on '{gt}': {e}")
                raise

def read_xml(xml_file,
             # for RO model only (i.e. different from EL / FL):
             label_text=1,
             label_head=2,
             label_marg=3,
             label_imgs=4,
             # no drop-capital in RO model, yet
             #label_drop=,
             label_seps=5,
):
    file_name = Path(xml_file).stem
    tree1 = ET.parse(xml_file, parser=ET.XMLParser(encoding='utf-8'))
    root1 = tree1.getroot()
    link = root1.tag.split('}')[0] + '}'

    page = root1.find(link + 'Page')
    y_len = int(page.attrib['imageHeight'])
    x_len = int(page.attrib['imageWidth'])

    index_tot_regions = []
    tot_region_ref = []
    for node in root1.iter((link + 'RegionRefIndexed',
                            link + 'OrderedGroupIndexed',
                            link + 'UnorderedGroupIndexed')):
        # recursive groups may or may not themselves reference regions
        if node.attrib and 'regionRef' in node.attrib:
            index_tot_regions.append(node.attrib['index'])
            tot_region_ref.append(node.attrib['regionRef'])

    ps = (root1.xpath('/pc:PcGts/pc:Page/pc:Border', namespaces=NS) +
          root1.xpath('/pc:PcGts/pc:Page/pc:PrintSpace', namespaces=NS))
    if len(ps):
        points = ps[0].find('pc:Coords', NS).get('points')
        ps_bbox = bbox_from_points(points)
    else:
        ps_bbox = [0, 0, None, None]

    co_text = {name: [] for name in ALL_DEFINED_TEXTREGION_TYPES}
    co_seps = []
    co_imgs = []
    co_tabs = []
    co_graphic = {name: [] for name in ALL_DEFINED_GRAPHIC_TYPES}

    id_text = {name: [] for name in ALL_DEFINED_TEXTREGION_TYPES}
    id_graphic = {name: [] for name in ALL_DEFINED_GRAPHIC_TYPES}
    id_imgs = []
    id_tabs = []

    for node in root1.iter():
        if not node.tag.endswith('Region'):
            continue
        if (p_h := find_coords_cont(node, link)) is None:
            continue
        if node.tag.endswith('}TextRegion'):
            subtype = 'paragraph'
            if node.attrib and 'type' in node.attrib:
                subtype = node.attrib.get('type', 'paragraph')
                if subtype not in ALL_DEFINED_TEXTREGION_TYPES:
                    continue
                if subtype == 'header':
                    subtype = 'heading'
                if subtype not in ['drop-capital',
                                   'heading',
                                   'marginalia',
                ]:
                    subtype = 'paragraph'
            text = ""
            for nn in node.iter(link + 'TextEquiv'):
                for vv in nn.iter(link + 'Unicode'):
                    text = vv.text
            co_text[subtype].append(p_h)
            id_text[subtype].append(node.attrib['id'])

        elif node.tag.endswith('}GraphicRegion'):
            subtype = 'decoration'
            if node.attrib and 'type' in node.attrib:
                subtype = node.attrib.get('type', 'decoration')
                if subtype not in ALL_DEFINED_GRAPHIC_TYPES:
                    continue
                if subtype not in ['handwritten-annotation',
                ]:
                    subtype = 'decoration'
            co_graphic[subtype].append(p_h)
            id_graphic[subtype].append(node.attrib['id'])

        elif node.tag.endswith('}ImageRegion'):
            co_imgs.append(p_h)
            id_imgs.append(node.attrib['id'])

        elif node.tag.endswith('}SeparatorRegion'):
            co_seps.append(p_h)

        elif node.tag.endswith('}TableRegion'):
            co_tabs.append(p_h)
            id_tabs.append(node.attrib['id'])

    img = np.zeros((y_len, x_len))
    if len(co_text['paragraph']):
        cv2.fillPoly(img, pts=co_text['paragraph'], color=label_text)
    if len(co_text['heading']):
        cv2.fillPoly(img, pts=co_text['heading'], color=label_head)
    if len(co_text['marginalia']):
        cv2.fillPoly(img, pts=co_text['marginalia'], color=label_marg)

    co_imgs.extend(co_graphic['decoration'])
    co_imgs.extend(co_graphic['handwritten-annotation'])
    if len(co_imgs):
        cv2.fillPoly(img, pts=co_imgs, color=label_imgs)
    id_imgs.extend(id_graphic['decoration'])
    id_imgs.extend(id_graphic['handwritten-annotation'])

    if len(co_seps):
        cv2.fillPoly(img, pts=co_seps, color=label_seps)

    return (tree1,
            root1,
            ps_bbox,
            file_name,
            id_text['paragraph'] +
            id_text['drop-capital'] +
            id_text['marginalia'] +
            id_imgs +
            id_tabs,
            id_text['heading'],
            co_text['paragraph'] +
            co_text['marginalia'] +
            co_imgs +
            co_tabs,
            co_text['heading'],
            tot_region_ref,
            x_len,
            y_len,
            index_tot_regions,
            img)

def overlay_layout_on_image(prediction, img, cx_ordered, cy_ordered, color, thickness):
    
    rgb_colors = [
        [255, 255, 255],
        [255, 0, 0],
        [0, 0, 255],
        [255, 0, 125],
        [125, 125, 125],
        [125, 125, 0],
        [0, 125, 255],
        [0, 125, 0],
        [125, 125, 125],
        [0, 125, 255],
        [125, 0, 125],
        [0, 255, 0],
        [255, 125, 0],
        [0, 255, 255],
        [255, 125, 125],
        [255, 0, 255],
    ]
    layout_only = np.zeros(prediction.shape + (3,), dtype=np.uint8)
    for label in np.unique(prediction):
        label_color = rgb_colors[int(label)]
        layout_only[prediction == label] = label_color

    #img = self.resize_image(img, layout_only.shape[0], layout_only.shape[1])
    layout_only = layout_only.astype(np.int32)
    for i in range(len(cx_ordered) - 1):
        start_point = (int(cx_ordered[i]), int(cy_ordered[i]))
        end_point = (int(cx_ordered[i+1]), int(cy_ordered[i+1]))
        layout_only = cv2.arrowedLine(layout_only, start_point, end_point, 
                                      color, thickness, tipLength=0.03)
                
    img = img.astype(np.int32)
    added_image = cv2.addWeighted(img, 0.5, layout_only, 0.1, 0)

    return added_image

def find_format_of_given_filename_in_dir(dir_imgs, f_name):
    return next(ind for ind in os.listdir(dir_imgs)
                if ind.startswith(f_name + '.'))
