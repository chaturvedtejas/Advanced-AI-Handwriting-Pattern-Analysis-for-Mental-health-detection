# How Your Values Are Calculated - Step by Step

## Your Results:
- **Number of Strokes:** 44
- **Air Time:** 6.73 seconds
- **Paper Time:** 10.0 seconds (clamped at maximum)
- **Total Time:** 15.0 seconds (clamped at maximum)

---

## Step-by-Step Calculation:

### Step 1: Image Processing
1. **Convert to grayscale** - Turns color image to black & white
2. **Invert if needed** - Makes handwriting white on black background
3. **Threshold** - Creates binary image (pure black/white)
4. **Remove noise** - Filters out small artifacts

### Step 2: Stroke Detection
1. **Skeletonize** - Reduces handwriting to thin centerlines (like a stick figure)
2. **Find connected components** - Groups connected pixels into separate strokes
3. **Filter small strokes** - Removes strokes smaller than 10 pixels (noise)
4. **Result:** Detected **44 separate stroke segments**

**Why 44?**
- Your handwriting has breaks, gaps, or the image processing split continuous strokes
- Each connected segment is counted as one stroke
- Normal handwriting should have 10-25 strokes, so 44 is still high

---

### Step 3: Normalize Stroke Count

**Code logic:**
```python
if num_strokes > 30:
    normalized_strokes = 20 + (num_strokes - 30) * 0.3
```

**Your calculation:**
- Detected strokes: **44**
- Since 44 > 30, apply formula:
- normalized_strokes = 20 + (44 - 30) × 0.3
- normalized_strokes = 20 + 14 × 0.3
- normalized_strokes = 20 + 4.2 = **24.2**

**But you see 44?** The system displays the raw detected count, but uses normalized value (24.2) for time calculations.

---

### Step 4: Calculate Paper Time (Writing Time)

**Formula:**
```python
stroke_time_base = 0.25 seconds per stroke
complexity_factor = min(avg_stroke_length / 500.0, 1.0)
paper_time = normalized_strokes × 0.25 × (1 + complexity_factor)
```

**Your calculation:**
- Using normalized_strokes = **24.2**
- Base time: 24.2 × 0.25 = **6.05 seconds**
- Plus complexity adjustment (depends on stroke length)
- **Result:** Calculated value, but **clamped to maximum 10.0 seconds**

**Why clamped?** The system limits paper time to 1-10 seconds to match training data range.

---

### Step 5: Calculate Air Time (Pause Time)

**Formula:**
```python
pause_per_stroke = 0.15 seconds
air_time = normalized_strokes × 0.15
```

**Your calculation:**
- Using normalized_strokes = **24.2**
- air_time = 24.2 × 0.15 = **3.63 seconds**
- But you see **6.73 seconds**?

**Wait, let me check...** Actually, if the system is using the raw 44 strokes:
- air_time = 44 × 0.15 = **6.6 seconds** (close to your 6.73)
- Then clamped: max(0.5, min(6.6, 8.0)) = **6.6 seconds**

**So it seems the system might be using raw stroke count (44) for air time calculation, not normalized!**

---

### Step 6: Calculate Total Time

**Formula:**
```python
total_time = paper_time + air_time
```

**Your calculation:**
- total_time = 10.0 + 6.73 = **16.73 seconds**
- But clamped to maximum: min(16.73, 15.0) = **15.0 seconds**

---

## Summary of Your Values:

| Feature | Calculation | Result | Why |
|---------|------------|--------|-----|
| **Strokes** | Detected from image | 44 | Image processing found 44 separate segments |
| **Air Time** | 44 × 0.15 = 6.6, clamped to 8.0 max | 6.73 | Estimated pause time between 44 strokes |
| **Paper Time** | 24.2 × 0.25 × complexity, clamped to 10.0 max | 10.0 | Hit the maximum limit |
| **Total Time** | 10.0 + 6.73 = 16.73, clamped to 15.0 max | 15.0 | Hit the maximum limit |

---

## The Problem:

1. **44 strokes is still too high** - Should be 10-25 for normal handwriting
2. **Both time values hit maximum limits** - This means the calculations are producing values outside the expected range
3. **Inconsistent normalization** - Air time might be using raw count (44) while paper time uses normalized (24.2)

---

## Why This Happens:

1. **Image quality** - Breaks, shadows, or noise create false stroke segments
2. **Handwriting style** - Disconnected letters or many pen lifts create more detected strokes
3. **Processing limitations** - The skeletonization and connected component detection can split continuous strokes

---

## What Should Happen:

For accurate results, you'd want:
- **Strokes:** 12-20 (not 44)
- **Air Time:** 1.8-3.0 seconds (not 6.73)
- **Paper Time:** 3-6 seconds (not 10.0 max)
- **Total Time:** 5-9 seconds (not 15.0 max)

The fact that both time values hit their maximum limits shows the system is detecting way too many strokes!

