# Attribution

TRON2 Studio continues [TRON2 Pose Studio](https://github.com/bcTiann/tron2-pose-studio) as an independent community project. It adapts the TRON2 integration in [CaP-X](https://github.com/bcTiann/cap-x). The original MIT notice is preserved in [LICENSE](LICENSE).

## Robot model

The application downloads the [LimX Dynamics DACH_TRON2A model](https://github.com/limxdynamics/tron2-robot-description/tree/9939c22e69d27653ec0ba8a505859a2903dd1a71/tron2a/DACH_TRON2A) at runtime, or reads a local copy provided by the operator. The distribution contains only checksum manifests for model assets. The model is separate from the software license. See the upstream [license](https://github.com/limxdynamics/tron2-robot-description/blob/9939c22e69d27653ec0ba8a505859a2903dd1a71/LICENSE), [notice](https://github.com/limxdynamics/tron2-robot-description/blob/9939c22e69d27653ec0ba8a505859a2903dd1a71/NOTICE) and [asset provenance](https://github.com/limxdynamics/tron2-robot-description/blob/9939c22e69d27653ec0ba8a505859a2903dd1a71/THIRD_PARTY_NOTICES.md).

## Conventions

The Prepare reference angles follow LimX tron2_env and tron2_openpi examples. The optional offset tool frames follow the approach convention used in the CaP-X Fast-RUA integration. Camera calibration measurements are supplied by the operator.

## Optional integration

The [RoboDojo overlay](integrations/robodojo/README.md) adapts [RoboDojo](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/a2bf7a7e640eea2d9df9e8d8b967c809d079ad13). Its [upstream MIT notice](integrations/robodojo/LICENSE) accompanies the changes. The optional conversion scripts reference the [Isaac model revision](https://github.com/limxdynamics/tron2-robot-description/tree/6c01fc07eb0d004bc9c79a3466bb0542fbe0daf7). Users supply the assets and external runtimes under their respective terms. The simulation gripper is an independent approximation.
