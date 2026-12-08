# Data location

The raw VisDrone2019 data that used to sit in this project now lives in one shared copy:

    E:\Projects\_datasets\VisDrone2019\
        Annotations\_train
        Annotations\annotations_test
        VisDrone2019-VID-val\
        images1\VisDrone2019-DET-test-challenge
        images1\VisDrone2019-DET-train
        images1\images

The project's scripts/configs were updated on 2026-10-25 to read from the shared folder
(via `../_datasets/VisDrone2019/...`), and the old empty `Annotations\` and `images1\` folders were removed.
Moved on 2026-10-25; see E:\Projects\_MOVE_MANIFEST.csv.
