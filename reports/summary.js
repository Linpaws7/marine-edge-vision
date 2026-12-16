const results = {
  "fp32": {
    "metrics": {
      "clean": {
        "tp": 48,
        "fp": 4,
        "fn": 6,
        "precision": 0.9231,
        "recall": 0.8889,
        "f1": 0.9057
      },
      "blur": {
        "tp": 26,
        "fp": 1,
        "fn": 28,
        "precision": 0.963,
        "recall": 0.4815,
        "f1": 0.642
      },
      "dim": {
        "tp": 44,
        "fp": 10,
        "fn": 10,
        "precision": 0.8148,
        "recall": 0.8148,
        "f1": 0.8148
      },
      "glare": {
        "tp": 32,
        "fp": 3,
        "fn": 22,
        "precision": 0.9143,
        "recall": 0.5926,
        "f1": 0.7191
      },
      "obstruction": {
        "tp": 37,
        "fp": 3,
        "fn": 17,
        "precision": 0.925,
        "recall": 0.6852,
        "f1": 0.7872
      }
    },
    "median_ms": 43.37,
    "p95_ms": 51.56,
    "fps": 22.63,
    "max_sampled_rss_mib": 201.43,
    "model_mib": 10.08
  },
  "int8": {
    "metrics": {
      "clean": {
        "tp": 47,
        "fp": 2,
        "fn": 7,
        "precision": 0.9592,
        "recall": 0.8704,
        "f1": 0.9126
      },
      "blur": {
        "tp": 21,
        "fp": 1,
        "fn": 33,
        "precision": 0.9545,
        "recall": 0.3889,
        "f1": 0.5526
      },
      "dim": {
        "tp": 37,
        "fp": 4,
        "fn": 17,
        "precision": 0.9024,
        "recall": 0.6852,
        "f1": 0.7789
      },
      "glare": {
        "tp": 30,
        "fp": 3,
        "fn": 24,
        "precision": 0.9091,
        "recall": 0.5556,
        "f1": 0.6897
      },
      "obstruction": {
        "tp": 34,
        "fp": 3,
        "fn": 20,
        "precision": 0.9189,
        "recall": 0.6296,
        "f1": 0.7473
      }
    },
    "median_ms": 35.13,
    "p95_ms": 45.76,
    "fps": 27.49,
    "max_sampled_rss_mib": 216.0,
    "model_mib": 4.15
  },
  "host": {
    "cpu": "Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz",
    "platform": "Linux",
    "python": "3.12.16",
    "openvino": "2026.5.1-23908-ab249a03430-releases/2026/5.1",
    "threads": 2
  }
};
