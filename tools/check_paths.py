"""Quick smoke check for resolved project and dataset paths."""

from visdrone.utils import paths

print("PROJECT_ROOT ->", paths.PROJECT_ROOT)
print("DATA_ROOT ->", paths.DATA_ROOT)
print("DET_TRAIN_IMAGES ->", paths.DET_TRAIN_IMAGES)
print("DET_TEST_DEV_IMAGES ->", paths.DET_TEST_DEV_IMAGES)
print("VID_VAL_SEQUENCES ->", paths.VID_VAL_SEQUENCES)
print("DATASET ->", paths.DATASET)
print("SPLITS ->", paths.SPLITS)
print("RUNS_PROJECT ->", paths.RUNS_PROJECT)
