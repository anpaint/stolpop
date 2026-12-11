# stolpop
Short Takeoff and Landing Plane Optimization

## Directory Layout

```
├── src/
│   └── stolpop/
│       ├── methods/
│       └── utilities/
├── .gitignore
├── pyproject.toml
├── README.md
└── requirements.txt
```

- **methods/**: Specific functions that will likely be used once in the overall process. One method should not include another (or at least try to). Each function should be its own `.py` file.
- **utilities/**: General functions that are used within methods. Each function should be its own `.py` file.
- **scripts/**: Any one-time run/executable scripts.
