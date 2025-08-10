#!/bin/bash

total=0
count=0

for zone in /sys/class/thermal/thermal_zone*/temp; do
    temp=$(cat "$zone")
    celsius=$((temp / 1000))
    echo "$celsius"
    total=$((total + celsius))
    count=$((count + 1))
done

echo "$total"
echo $((total / count))