#!/bin/bash

# Check if the tar.gz file name argument is provided
if [ -z "$1" ]; then
    echo "❌ Please provide the desired tar.gz file name as an argument."
    echo "Usage: bash package_submission.sh <tar_gz_file_name>"
    return 1
fi

tar_name="$1.tar.gz"

# Function to check files in a directory
check_model_files() {
    local dir=$1
    local missing_files=()
    
    # Check for tensorboard event file
    if ! ls "$dir"/events.out.tfevents* 1> /dev/null 2>&1; then
        missing_files+=("events.out.tfevents file")
    fi
    
    # Check for model config and trained model files
    if [ ! -f "$dir/model_config.json" ]; then
        missing_files+=("model_config.json")
    fi
    
    # Check for trained_model*.json file
    if ! ls "$dir"/trained_model*.json 1> /dev/null 2>&1; then
        missing_files+=("trained_model*.json file")
    fi
    
    if [ ${#missing_files[@]} -ne 0 ]; then
        echo "❌ Missing files in $dir:"
        printf '%s\n' "${missing_files[@]}"
        return 1
    fi
    
    echo "✅ All required files present in $dir"
    return 0
}

# Function to check if a file exists
check_file() {
    local file=$1
    if [ ! -f "$file" ]; then
        echo "❌ Missing file: $file"
        return 1
    fi
    echo "✅ Found file: $file"
    return 0
}

# Initialize error flag
has_errors=false

echo "🔍 Checking problem_1 model directories..."
model_dirs=(
    "problem_1/1_1_compare_model_1"
    "problem_1/1_1_compare_model_2"
    "problem_1/1_1_compare_model_3"
    "problem_1/1_2_feature_engineering_1"
    "problem_1/1_2_feature_engineering_2"
    "problem_1/1_2_feature_engineering_3"
    "problem_1/1_3_best_model"
)

for dir in "${model_dirs[@]}"; do
    if ! check_model_files "$dir"; then
        has_errors=true
    fi
done

echo -e "\n🔍 Checking report files..."
if ! check_file "problem_1/1_1_ensemble_report.md"; then
    has_errors=true
fi
if ! check_file "problem_1/1_2_feature_engineering.md"; then
    has_errors=true
fi

echo -e "\n🔍 Checking problem_2 files..."
if ! check_file "problem_2/modeling.py"; then
    has_errors=true
fi

echo -e "\n🔍 Checking problem_2/best_model contents..."
best_model_files=(
    "problem_2/best_model/model.pth"
    "problem_2/best_model/optim.pth"
    "problem_2/best_model/performance.json"
    "problem_2/best_model/scheduler.pth"
)

for file in "${best_model_files[@]}"; do
    if ! check_file "$file"; then
        has_errors=true
    fi
done

# If there are any errors, exit
if [ "$has_errors" = true ]; then
    echo -e "\n❌ Some required files are missing. Please fix the issues above before proceeding."
    return 1
fi

echo -e "\n📦 All required files are present. Creating submission directories..."

# Create submit_final directory
echo "Creating submit_final directory..."
mkdir -p submit_final

# Copy all verified directories and files
echo "Copying files to submit_final..."
cp -r problem_1 submit_final/
cp -r problem_2 submit_final/
cp feature_engineering.py submit_final/

# Create submit_notebook directory and copy notebooks
echo "Creating submit_notebook directory..."
mkdir -p submit_notebook

notebooks=(
    "final_project_0_eda.ipynb"
    "final_project_1_ensemble.ipynb"
    "final_project_2_nn.ipynb"
)

for notebook in "${notebooks[@]}"; do
    if ! check_file "$notebook"; then
        echo "❌ Missing notebook: $notebook"
        return 1
    fi
    cp "$notebook" submit_notebook/
done

echo -e "\n✅ Submission preparation completed successfully!"
echo "The following directories have been created:"
echo "- submit_final/: Contains all model files and code"
echo "- submit_notebook/: Contains all required notebooks"

# Create the tar.gz archive
echo -e "\n📦 Creating tar.gz archive $tar_name..."
if tar -czvf "$tar_name" submit_final/ submit_notebook/; then
    echo "✅ Successfully created the tar.gz archive: $tar_name"
    echo "You can now submit $tar_name"
else
    echo "❌ Failed to create the tar.gz archive."
    return 1
fi