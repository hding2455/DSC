from PIL import Image

from mmdet.datasets import VOCDataset


def test_xml_image_dimensions(tmp_path, recwarn):
    root = tmp_path / 'VOC2007'
    annotations = root / 'Annotations'
    images = root / 'JPEGImages'
    annotations.mkdir(parents=True)
    images.mkdir()
    ids = root / 'ids.txt'
    ids.write_text('from_xml\nfrom_jpeg\n')
    (annotations / 'from_xml.xml').write_text(
        '<annotation><size><width>55</width><height>37</height></size>'
        '</annotation>')
    (annotations / 'from_jpeg.xml').write_text('<annotation/>')
    Image.new('RGB', (127, 93)).save(images / 'from_jpeg.jpg')

    dataset = VOCDataset(
        ann_file=str(ids), img_prefix=str(root), pipeline=[], test_mode=True)

    sizes = [(row['width'], row['height']) for row in dataset.data_infos]
    assert sizes == [(55, 37), (127, 93)]
    assert not any(issubclass(w.category, ResourceWarning)
                   and 'from_jpeg.jpg' in str(w.message) for w in recwarn)
