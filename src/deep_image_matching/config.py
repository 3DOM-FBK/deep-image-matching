import ast
import json
import logging
import shutil
import sys
from copy import deepcopy
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from pprint import pprint

import yaml

from .constants import GeometricVerification, Quality, TileSelection
from .utils.logger import change_logger_level

logger = logging.getLogger("dim")

# Default CLI options for the deep image matching tool.
cli_options_defaults = {
    "gui": False,
    "dir": None,
    "images": None,
    "outs": None,
    "pipeline": None,
    "config_file": None,
    "quality": "high",
    "tiling": "none",
    "strategy": "matching_lowres",
    "pair_file": None,
    "overlap": None,
    "global_feature": None,
    "db_path": None,
    "upright": False,
    "skip_reconstruction": False,
    "force": False,
    "verbose": False,
    "graph": True,
    "openmvg": None,
    "camera_options": None,
    "gpu": None,
}

# General configuration for the matching process.
# It defines the quality of the matching process, the tile selection strategy, the tiling grid, the overlap between tiles, the geometric verification method, and the geometric verification parameters.
conf_general = {
    # Behaviour on out-of-memory errors: "skip" (skip the item and report it) or "raise"
    "on_oom": "skip",
    # Image resolution presets:
    #   Quality.HIGHEST (x2)
    #   Quality.HIGH (x1 - full resolutions)
    #   Quality.MEDIUM (x1/2)
    #   Quality.LOW (x1/4)
    #   Quality.LOWEST (x1/8)
    "quality": Quality.HIGH,
    # Tile selection approach:
    #   TileSelection.NONE (no tile selection, use entire images),
    #   TileSelection.PRESELECTION (select tiles based on a low resolution matching),
    #   TileSelection.GRID (match all the corresponding tiles in a grid)
    #   TileSelection.EXHAUSTIVE (match all the possible pairs of tiles)
    "tile_selection": TileSelection.PRESELECTION,
    # Size of the tiles in pixels (width, height) or (x, y)
    "tile_size": (2400, 2000),
    # Overlap between tiles in pixels
    "tile_overlap": 10,
    # Size of the low resolution tiles used for the tile preselection
    "tile_preselection_size": 2000,
    # Minimum number of matches per tile
    "min_matches_per_tile": 10,
    # Use geomertic verification for each tile pair (if tiling is used)
    "geometric_verification_per_tile": False,
    "gv_threshold_in_tiles_matching": 4,
    # Geometric verification method and parameters:
    #   GeometricVerification.NONE (no geometric verification),
    #   GeometricVerification.PYDEGENSAC (use pydegensac),
    #   GeometricVerification.MAGSAC (use opencv MAGSAC),
    #   Other methods: RANSAC, LMEDS, RHO, USAC_DEFAULT, USAC_PARALLEL, USAC_FM_8PTS, USAC_FAST, USAC_ACCURATE, USAC_PROSAC, USAC_MAGSAC
    "geom_verification": GeometricVerification.MAGSAC,
    "gv_threshold": 4,
    "gv_confidence": 0.99999,
    # Minimum number of inliers matches and minumum inlier ratio per pair
    "min_inliers_per_pair": 15,
    "min_inlier_ratio_per_pair": 0.15,
    # Even if the features are extracted by tiles, you can try to match the features of the entire image first (if the number of features is not too high and they can fit into memory). Default is False.
    "try_match_full_images": False,
    "preselection_pipeline": "superpoint+lightglue",
}


# The configuration for DeepImageMatcher is defined as a dictionary with the following keys:
# - 'extractor': extractor configuration
# - 'matcher': matcher configuration
# The 'extractor' and 'matcher' values must contain a 'name' key with the name of the extractor/matcher to be used. Additionally, the other parameters of the extractor/matcher can be specified.
confs = {
    "superpoint+lightglue": {
        "extractor": {
            "name": "superpoint",
            "nms_radius": 3,
            "keypoint_threshold": 0.0005,
            "max_keypoints": 2048,
        },
        "matcher": {
            # Refer to https://github.com/cvg/LightGlue/tree/main for the meaning of the parameters
            "name": "lightglue",
            "n_layers": 9,
            "mp": False,  # enable mixed precision
            "flash": True,  # enable FlashAttention if available.
            "depth_confidence": 0.95,  # early stopping, disable with -1
            "width_confidence": 0.99,  # point pruning, disable with -1
            "filter_threshold": 0.1,  # match threshold
        },
    },
    "superpoint+lightglue_fast": {
        "extractor": {
            "name": "superpoint",
            "nms_radius": 3,
            "keypoint_threshold": 0.001,
            "max_keypoints": 1024,
        },
        "matcher": {
            "name": "lightglue",
            "n_layers": 7,
            "mp": False,  # enable mixed precision
            "flash": True,  # enable FlashAttention if available.
            "depth_confidence": 0.95,  # early stopping, disable with -1
            "width_confidence": 0.99,  # point pruning, disable with -1
            "filter_threshold": 0.1,  # match threshold
        },
    },
    "superpoint+flexglue": {
        "extractor": {
            "name": "superpoint",
            "nms_radius": 3,
            "keypoint_threshold": 0.0005,
            "max_keypoints": 2048,
        },
        "matcher": {
            # Refer to https://github.com/cvg/FlexGlue for the meaning of the parameters
            "name": "flexglue",
            "n_layers": 9,
            "filter_threshold": 0.1,  # match threshold
            "max_distance_px": 3.0,  # in pixels of the 512x512 input
            "min_covisibility": 0.0,  # reject image pairs below this covisibility score
        },
    },
    "superpoint+superglue": {
        "extractor": {
            "name": "superpoint",
            "nms_radius": 3,
            "keypoint_threshold": 0.0005,
            "max_keypoints": 4096,
        },
        "matcher": {
            "name": "superglue",
            "weights": "outdoor",
            "match_threshold": 0.3,
            "sinkhorn_iterations": 100,
        },
    },
    "superpoint+kornia_matcher": {
        "extractor": {
            "name": "superpoint",
            "nms_radius": 3,
            "keypoint_threshold": 0.0005,
            "max_keypoints": 4096,
        },
        "matcher": {"name": "kornia_matcher", "match_mode": "smnn", "th": 0.95},
    },
    "superpoint_open+kornia_matcher": {
        "extractor": {
            "name": "superpoint_open",
            "nms_radius": 5,
            "keypoint_threshold": 0.005,
            "max_keypoints": 4096,
        },
        "matcher": {"name": "kornia_matcher", "match_mode": "smnn", "th": 0.95},
    },
    "liftfeat+kornia_matcher": {
        "extractor": {
            "name": "liftfeat",
            "max_keypoints": 4096,
            "detect_threshold": 0.05,
        },
        "matcher": {"name": "kornia_matcher", "match_mode": "smnn", "th": 0.99},
    },
    "ripe+kornia_matcher": {
        "extractor": {
            "name": "ripe",
            "max_keypoints": 4096,
            "detect_threshold": 0.5,
        },
        "matcher": {"name": "kornia_matcher", "match_mode": "smnn", "th": 0.95},
    },
    "disk+lightglue": {
        "extractor": {
            "name": "disk",
            "max_keypoints": 4096,
            "nms_window_size": 5,
            "detection_threshold": 0.0,
            "pad_if_not_divisible": True,
        },
        "matcher": {
            "name": "lightglue",
        },
    },
    "xfeat+lighterglue": {
        "extractor": {
            "name": "xfeat",
            "max_num_keypoints": 4096,
        },
        "matcher": {
            "name": "lighterglue",
        },
    },
    "aliked+lightglue": {
        "extractor": {
            "name": "aliked",
            "model_name": "aliked-n16rot",
            "max_num_keypoints": 4000,
            "detection_threshold": 0.2,
            "nms_radius": 3,
        },
        "matcher": {
            "name": "lightglue",
            "n_layers": 9,
            "depth_confidence": 0.95,  # early stopping, disable with -1
            "width_confidence": 0.99,  # point pruning, disable with -1
            "filter_threshold": 0.1,  # match threshold
        },
    },
    "aliked+kornia_matcher": {
        "extractor": {
            "name": "aliked",
            "model_name": "aliked-n16rot",
            "max_num_keypoints": 4000,
            "detection_threshold": 0.2,
            "nms_radius": 3,
        },
        "matcher": {"name": "kornia_matcher", "match_mode": "smnn", "th": 0.95},
    },
    "rdd_sparse+lightglue": {
        "extractor": {
            "name": "rdd_sparse",
            "max_num_keypoints": 4000,
        },
        "matcher": {
            "name": "lightglue",
            "n_layers": 9,
            "depth_confidence": 0.95,  # early stopping, disable with -1
            "width_confidence": 0.99,  # point pruning, disable with -1
            "filter_threshold": 0.1,  # match threshold
            "input_dim": 256,  # RDD descriptor dimension
            "weights": "../../rdd/RDD/weights/RDD_lg-v2.pth",  # path to the weights
        },
    },
    "orb+kornia_matcher": {
        "extractor": {
            "name": "orb",
        },
        "matcher": {"name": "kornia_matcher", "match_mode": "snn"},
    },
    "sift+kornia_matcher": {
        "extractor": {
            "name": "sift",
            "n_features": 2048,
            "nOctaveLayers": 3,
            "contrastThreshold": 0.0004,
            "edgeThreshold": 10,
            "sigma": 1.6,
        },
        "matcher": {"name": "kornia_matcher", "match_mode": "smnn", "th": 0.85},
    },
    "loftr": {
        "extractor": {"name": "no_extractor"},
        "matcher": {"name": "loftr", "pretrained": "outdoor"},
    },
    "se2loftr": {
        "extractor": {"name": "no_extractor"},
        "matcher": {"name": "se2loftr", "pretrained": "outdoor"},
    },
    "roma": {
        "extractor": {"name": "no_extractor"},
        "matcher": {"name": "roma", "pretrained": "outdoor"},
    },
    "srif": {
        "extractor": {"name": "no_extractor"},
        "matcher": {
            "name": "srif",
            "pretrained": "outdoor",
        },  ################################################### togliere outdoor
    },
    "superpoint+lightglue_pair": {
        "extractor": {"name": "no_extractor"},
        "matcher": {
            "name": "superpoint_lightglue_pair",
            "sp_cfg": {
                "nms_radius": 5,
                "max_keypoints": 4000,
                "keypoint_threshold": 0.005,
            },
            "lg_cfg": {
                "features": "superpoint",
                "n_layers": 9,
                "depth_confidence": 0.9,
                "width_confidence": 0.95,
                "filter_threshold": 0.3,
                "flash": True,
            },
        },
    },
    "keynetaffnethardnet+kornia_matcher": {
        "extractor": {
            "name": "keynetaffnethardnet",
            "n_features": 4000,
            "upright": False,
        },
        "matcher": {"name": "kornia_matcher", "match_mode": "smnn", "th": 0.95},
    },
    "dedode+kornia_matcher": {
        "extractor": {
            "name": "dedode",
            "n_features": 4000,
            "upright": False,
        },
        "matcher": {"name": "kornia_matcher", "match_mode": "smnn", "th": 0.99},
    },
    # "sift+lightglue": {
    #     "extractor": {
    #         "name": "sift",
    #         "model_name": "aliked-n16rot",
    #         "max_num_keypoints": 4000,
    #         "detection_threshold": 0.2,
    #         "nms_radius": 3,
    #     },
    #     "matcher": {
    #         "name": "lightglue",
    #         "n_layers": 9,
    #         "depth_confidence": 0.95,  # early stopping, disable with -1
    #         "width_confidence": 0.99,  # point pruning, disable with -1
    #         "filter_threshold": 0.1,  # match threshold
    #     },
    # },
}

opt_zoo = {
    "extractors": [
        "superpoint",
        "superpoint_open",
        "alike",
        "aliked",
        "disk",
        "dedode",
        "keynetaffnethardnet",
        "orb",
        "sift",
        "no_extractor",
        "rdd_sparse",
        "liftfeat",
        "ripe",
        "xfeat",
    ],
    "matchers": [
        "superglue",
        "lightglue",
        "flexglue",
        "loftr",
        "se2loftr",
        "srif",
        "adalam",
        "kornia_matcher",
        "roma",
        "lighterglue",
        "superpoint_lightglue_pair",
    ],
    "retrieval": ["netvlad", "openibl", "cosplace", "dir"],
    "matching_strategy": [
        "bruteforce",
        "sequential",
        "retrieval",
        "custom_pairs",
        "matching_lowres",
        "covisibility",
    ],
    "upright_strategy": ["custom", "2clusters", "exif"],
}


@dataclass
class Config:
    """
    Configuration class for deep image matching.

    This class represents the configuration settings for deep image matching. It provides methods to parse user input,
    retrieve configuration options, update configuration from a YAML file, print the configuration settings, and save
    the configuration to a file.

    Attributes:
        _default_cli_opts (dict): The default command-line options.
        _cfg (dict): The configuration dictionary with the following keys: general, extractor, matcher.
        config_file (Path): The path to the configuration file.

    Methods:
        general: Get the general configuration options.
        extractor: Get the extractor configuration options.
        matcher: Get the matcher configuration options.
        as_dict: Get the configuration dictionary.
        get_config: Get a specific configuration by name.
        get_pipelines: Get a list of available pipeline names.
        get_matching_strategies: Get a list of available matching strategy names.
        get_extractor_names: Get a list of available extractor names.
        get_matcher_names: Get a list of available matcher names.
        get_retrieval_names: Get a list of available retrieval names.
        get_upright_options: Get a list of available upright options.
        parse_general_config: Parse the user configuration and perform checks on the input arguments.
        update_from_yaml: Update the configuration from a YAML file.
        print: Print the configuration settings.
        save: Save the configuration to a file.
    """

    # Input arguments passed to the constructor
    args: dict

    # Internal fields with factory defaults
    _default_cli_opts: dict = field(
        init=False, repr=False, default_factory=lambda: deepcopy(cli_options_defaults)
    )

    _cfg: dict = field(
        init=False,
        repr=False,
        default_factory=lambda: {
            "general": {},
            "extractor": {},
            "matcher": {},
        },
    )

    config_file: Path = field(init=False, repr=False)

    def __post_init__(self):
        """
        Initialize the Config object after dataclass initialization.
        """
        # Parse input arguments
        general = self.parse_general_config(self.args)

        # Build configuration dictionary
        self._cfg["general"] = {**conf_general, **general}
        features_config = self.get_config(self.args["pipeline"])
        self._cfg["extractor"] = features_config["extractor"]
        self._cfg["matcher"] = features_config["matcher"]

        # If the user has provided a configuration file, update the configuration
        if "config_file" in self.args and self.args["config_file"] is not None:
            config_file = Path(self.args["config_file"]).resolve()
            if not config_file.exists():
                raise FileNotFoundError(f"Configuration file {config_file} not found.")
            self.update_from_yaml(config_file)
            self.print()

        self.config_file = self._cfg["general"]["output_dir"] / "config.json"
        self.save(self.config_file)

    @property
    def general(self):
        return self._cfg["general"]

    @property
    def extractor(self):
        return self._cfg["extractor"]

    @property
    def matcher(self):
        return self._cfg["matcher"]

    # def __repr__(self) -> str:
    #     return "DeepImageMatching Configuration Object"

    def as_dict(self) -> dict:
        """
        Get the configuration dictionary.

        Returns:
            dict: The configuration dictionary.
        """
        return self._cfg

    @staticmethod
    def get_config(name: str) -> dict:
        """
        Get a specific configuration by name.

        Args:
            name (str): The name of the configuration.

        Returns:
            dict: The configuration dictionary.

        Raises:
            ValueError: If the configuration name is invalid.
        """
        try:
            return confs[name]
        except KeyError:
            raise ValueError(f"Invalid configuration name: {name}")

    @staticmethod
    def get_pipelines() -> list:
        return list(confs.keys())

    @staticmethod
    def get_matching_strategies() -> list:
        return opt_zoo["matching_strategy"]

    @staticmethod
    def get_extractor_names() -> list:
        return opt_zoo["extractors"]

    @staticmethod
    def get_matcher_names() -> list:
        return opt_zoo["matchers"]

    @staticmethod
    def get_retrieval_names() -> list:
        return opt_zoo["retrieval"]

    @staticmethod
    def get_upright_options() -> list:
        return opt_zoo["upright_strategy"]

    def parse_general_config(self, input_args: dict) -> dict:
        """
        Parses the user configuration and performs checks on the input arguments.

        Args:
            input_args (dict): The input arguments provided by the user (e.g., from CLI parser).

        Returns:
            dict: The configuration dictionary with the following keys: general, extractor, matcher.

        """
        args = {**self._default_cli_opts, **input_args}

        # Check that at least one of the two options is provided
        if args["images"] is None and args["dir"] is None:
            raise ValueError(
                "Invalid input. Either '--images' or '--dir' option must be provided."
            )

        # If the project directory is not provided, check that the image folder is provided (and it valid)
        if args["dir"] is None:
            args["images"] = Path(args["images"])
            if not args["images"]:
                raise ValueError(
                    "Invalid input. '--images' option is required when '--dir' option is not provided."
                )
            if not args["images"].exists() or not args["images"].is_dir():
                raise ValueError(
                    f"Invalid images folder {args['images']}. Direcotry does not exist"
                )
            args["dir"] = args["images"].parent
        else:
            args["dir"] = Path(args["dir"])
            # Check and defines all input/output folders
            if not args["dir"].exists() or not args["dir"].is_dir():
                raise ValueError(f"Folder {args['dir']} does not exist")
            else:
                if not args["dir"].exists() or not args["dir"].is_dir():
                    raise ValueError(f"Folder {args['dir']} does not exist")

        # Check images folder
        if args["images"] is None:
            args["images"] = args["dir"] / "images"
            if not args["images"].exists() or not args["images"].is_dir():
                raise ValueError(
                    "'images' folder not found in project directory. Create an 'images' folder containing all the images or use '--images' option to specify a valid folder."
                )
        else:
            args["images"] = Path(args["images"])
            if not args["images"].exists() or not args["images"].is_dir():
                raise ValueError(
                    f"Invalid images folder {args['images']}. Direcotry does not exist"
                )

        # if output folder is not provided, use the default one
        if args["outs"] is None:
            args["outs"] = (
                args["dir"]
                / f"results_{args['pipeline']}_{args['strategy']}_quality_{args['quality']}"
            )
        else:
            args["outs"] = Path(args["outs"])

        if args["outs"].exists():
            if args["force"]:
                logger.warning(
                    f"{args['outs']} already exists, but the '--force' option is used. Deleting the folder."
                )
                shutil.rmtree(args["outs"])
            else:
                logger.warning(
                    "Output folder already exists. Results will be overwritten (reusing existing features is not yet implemented). Do you want to continue anyway? (yes/no)"
                )
                if input("Type 'yes' to continue: ").lower() != "yes":
                    logger.error(
                        "Exiting. Please use '--force' option to overwrite the existing folder."
                    )
                    sys.exit(1)
        args["outs"].mkdir(parents=True, exist_ok=True)

        # Check extraction and matching configuration
        if args["pipeline"] is None or args["pipeline"] not in confs:
            raise ValueError(
                "Invalid config. --pipeline option is required and must be a valid pipeline. Check --help for details"
            )
        pipeline = args["pipeline"]
        extractor = confs[pipeline]["extractor"]["name"]
        if extractor not in opt_zoo["extractors"]:
            raise ValueError(
                f"Invalid extractor option: {extractor}. Valid options are: {opt_zoo['extractors']}"
            )
        matcher = confs[pipeline]["matcher"]["name"]
        if matcher not in opt_zoo["matchers"]:
            raise ValueError(
                f"Invalid matcher option: {matcher}. Valid options are: {opt_zoo['matchers']}"
            )

        # Check matching strategy and related options
        if args["strategy"] not in opt_zoo["matching_strategy"]:
            raise ValueError(
                f"Invalid strategy option: {args['strategy']}. Valid options are: {opt_zoo['matching_strategy']}. Check --help for details"
            )

        if args["strategy"] == "sequential":
            num_imgs = len(list(args["images"].glob("*")))
            if args["overlap"] is None or not isinstance(args["overlap"], int):
                raise ValueError(
                    "Invalid overlap. --overlap 'int' option is required when --strategy is set to sequential"
                )
            elif args["overlap"] < 1:
                raise ValueError(
                    "Invalid overlap. --overlap must be a positive integer greater than 0"
                )
            elif args["overlap"] >= num_imgs - 1:
                raise ValueError(
                    "Invalid overlap. --overlap must be less than the number of images-1"
                )

        elif args["strategy"] == "retrieval":
            if args["global_feature"] is None:
                raise ValueError(
                    "--global_feature option is required when --strategy is set to retrieval"
                )
            elif args["global_feature"] not in opt_zoo["retrieval"]:
                raise ValueError(
                    f"Invalid global_feature option: {args['global_feature']}. Valid options are: {opt_zoo['retrieval']}"
                )

        elif args["strategy"] == "covisibility":
            if args["db_path"] is None:
                raise ValueError(
                    "--db_path option is required when --strategy is set to covisibility"
                )
            args["db_path"] = Path(args["db_path"])
            if not args["db_path"].exists():
                raise ValueError(f"File {args['db_path']} does not exist")

        elif args["strategy"] == "custom_pairs":
            if args["pair_file"] is None:
                raise ValueError(
                    "--pair_file option is required when --strategy is set to custom_pairs"
                )
            args["pair_file"] = Path(args["pair_file"])
            if not args["pair_file"].exists():
                raise ValueError(f"File {args['pair_file']} does not exist")

        if args["strategy"] != "custom_pairs":
            args["pair_file"] = args["outs"] / "pairs.txt"

        if args["verbose"]:
            change_logger_level(logger.name, "debug")

        if args["openmvg"] is not None:
            args["openmvg"] = Path(args["openmvg"])
            if not args["openmvg"].exists():
                raise ValueError(f"File {args['openmvg']} does not exist")

        if args["camera_options"] is not None:
            if Path(args["camera_options"]).suffix != ".yaml":
                raise ValueError("File passed to --camera_options must be .yaml file")

        if args["upright"] is True:
            if args["strategy"] == "matching_lowres":
                raise ValueError(
                    "With option '--upright' is not possible to use '--strategy matching_lowres', since pairs are chosen with superpoint+lightglue that is not rotation invariant. Use another strategy, e.g. 'bruteforce'."
                )

        # Build configuration dictionary
        cfg = {
            "image_dir": args["images"],
            "output_dir": args["outs"],
            "quality": Quality[args["quality"].upper()],
            "tile_selection": TileSelection[args["tiling"].upper()],
            "matching_strategy": args["strategy"],
            "retrieval": args["global_feature"],
            "pair_file": args["pair_file"],
            "overlap": args["overlap"],
            "db_path": args["db_path"],
            "upright": args["upright"],
            "verbose": args["verbose"],
            "graph": args["graph"],
            "skip_reconstruction": args["skip_reconstruction"],
            "openmvg_conf": args["openmvg"],
            "camera_options": args["camera_options"],
            "gpu": args["gpu"],
        }

        return cfg

    def update_from_yaml(self, path: Path):
        """
        Update the configuration from a YAML file.

        Args:
            path (Path): The path to the YAML file.

        Raises:
            FileNotFoundError: If the configuration file is not found.
            ValueError: If the extractor name in the configuration file does not match with the extractor chosen from CLI or GUI.
            ValueError: If the matcher name in the configuration file does not match with the matcher chosen from CLI or GUI.

        """
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(f"Configuration file {path} not found.")

        print(f"Using a custom configuration file: {path}")

        with open(path) as file:
            cfg = yaml.safe_load(file)

        if "general" in cfg:
            if "quality" in cfg["general"]:
                cfg["general"]["quality"] = Quality[cfg["general"]["quality"].upper()]
            if "tile_selection" in cfg["general"]:
                cfg["general"]["tile_selection"] = TileSelection[
                    cfg["general"]["tile_selection"].upper()
                ]
            if "geom_verification" in cfg["general"]:
                cfg["general"]["geom_verification"] = GeometricVerification[
                    cfg["general"]["geom_verification"].upper()
                ]
            if "tile_size" in cfg["general"]:
                tile_sz = cfg["general"]["tile_size"]
                if isinstance(tile_sz, tuple):
                    tile_sz = tuple([int(x) for x in tile_sz])
                    cfg["general"]["tile_size"] = tile_sz
                elif isinstance(tile_sz, str):
                    cfg["general"]["tile_size"] = ast.literal_eval(tile_sz)
                elif isinstance(tile_sz, list):
                    cfg["general"]["tile_size"] = tuple(tile_sz)
                else:
                    raise ValueError(
                        f"Invalid tile_size option: {tile_sz} in the configuration file {path}. Valid options are: Tuple[int, int], str, list"
                    )

            self._cfg["general"].update(cfg["general"])

        if "extractor" in cfg:
            if "name" not in cfg["extractor"]:
                logger.error(
                    f"Extractor name is missing in configuration file {path}. Please specify the extractor name for which you want to update the configuration."
                )
                exit(1)
            if cfg["extractor"]["name"] != self._cfg["extractor"]["name"]:
                logger.warning(
                    f"Extractor name in configuration file {path} does not match with the extractor chosen from CLI or GUI. The custom configuration is not set, but matching is run with the default options."
                )
            self._cfg["extractor"].update(cfg["extractor"])
        if "matcher" in cfg:
            if "name" not in cfg["matcher"]:
                logger.error(
                    f"Matcher name is missing in configuration file {path}. Please specify the matcher name for which you want to update the configuration."
                )
                exit(1)
            if cfg["matcher"]["name"] != self._cfg["matcher"]["name"]:
                logger.warning(
                    f"Matcher name in configuration file {path} does not match with the matcher chosen from CLI or GUI. The custom configuration is not set, but matching is run with the default options."
                )
            self._cfg["matcher"].update(cfg["matcher"])

    def print(self):
        """
        Print the configuration settings.

        This method prints the general, extractor, and matcher configuration settings.
        """
        print("Config general:")
        pprint(self.general)
        print("\n")
        print("Config extractor:")
        pprint(self.extractor)
        print("\n")
        print("Config matcher:")
        pprint(self.matcher)
        print("\n")

    def save(self, path: Path | str | None = None):
        """Save configuration to file.

        Args:
            path (Path, optional): The path where the configuration will be saved. If not provided, the default
                configuration file path will be used.

        """
        if path is None:
            path = self.config_file
        else:
            path = Path(path)
            path.parent.mkdir(parents=True, exist_ok=True)

        cfg = deepcopy(self._cfg)

        # Convert enums to strings
        for k, v in cfg.items():
            for kk, vv in v.items():
                if isinstance(vv, Enum):
                    cfg[k][kk] = vv.name

        # Convert Path objects to strings
        for k, v in cfg.items():
            for kk, vv in v.items():
                if isinstance(vv, Path):
                    cfg[k][kk] = str(vv)

        with open(str(path), "w") as file:
            json.dump(cfg, file, indent=4)
