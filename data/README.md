# Data Directory

This directory contains datasets for the social media activity simulator.

## Expected Format

The optimizer expects a CSV file with the following columns:

| Column | Type | Required | Description |
|--------|------|----------|-------------|
| *(index)* | int | | Row index (unnamed first column) |
| `action_id` | string | | Unique identifier for the action |
| `timestamp` | ISO 8601 datetime | ✓ | When the action occurred (with timezone) |
| `author_id` | string | ✓ | User who performed the action |
| `action_type` | string | | Type of action: `post`, `reshare`, etc. |
| `target_action_id` | string | | ID of the action being targeted (empty for posts) |
| `target_author_id` | string | | User who received the action (empty for posts) |
| `extra` | string | | Additional metadata vector (e.g., [credibility scores]) |

**Note**: The optimizer only uses `timestamp`, `author_id`, and `target_author_id`. Other columns are ignored but preserved for compatibility.

## Mock Dataset

`mock_dataset.csv` is a minimal example for testing. It contains:
- 20 actions
- 15 unique users
- 3 days of activity
- Mix of `post` and `reshare` actions

**Note**: This mock dataset is too small for meaningful optimization. It's provided only to verify the code runs correctly.

```bash
# Quick test with mock data
python run.py burr data/mock_dataset.csv --trials 10
```

## Real Dataset

The actual dataset used in the paper (`vaccinitaly_dataset.csv`) is not included in this repository due to size (~78 MB) and privacy considerations.

**Dataset statistics:**
- Users: 76,478
- Date range: 2020-12-20 to 2021-10-22 (307 days)
- Total actions: 819,952

To replicate the experiments, you can:
1. Use your own social media dataset in the expected format
2. Contact the authors for access to the original dataset
3. Use publicly available Twitter/X datasets (e.g., from Kaggle or academic repositories)
