# Environment Variables Configuration

This project requires several environment variables to be set for proper operation. Create a `.env` file in the project root or set these variables in your system environment.

## Required Environment Variables

### API Configuration
```bash
# Azure OpenAI API Key (Required)
GRAPHRAG_API_KEY=your_azure_openai_api_key_here

# Azure OpenAI API Base URL (Optional - defaults to your current endpoint)
GRAPHRAG_API_BASE=https://your-resource-name.openai.azure.com/

# Azure OpenAI API Version (Optional - defaults to 2024-02-15-preview)
GRAPHRAG_API_VERSION=2024-02-15-preview

# Azure OpenAI Deployment Names (Optional - defaults to your current deployments)
GRAPHRAG_DEPLOYMENT_NAME=gpt-4o_model
GRAPHRAG_EMBEDDING_DEPLOYMENT_NAME=text-embedding-ada-002
```

### Data Configuration
```bash
# Output directory path (Optional - defaults to ./output/20240721-094231/artifacts)
GRAPHRAG_OUTPUT_DIR=./output/20240721-094231/artifacts
```

## Setting Up Environment Variables

### Option 1: Using .env file (Recommended for development)
1. Create a `.env` file in the project root directory
2. Add the environment variables as shown above
3. The `.env` file is automatically ignored by git (see `.gitignore`)

### Option 2: System Environment Variables
Set the variables in your system environment:

**Windows (PowerShell):**
```powershell
$env:GRAPHRAG_API_KEY="your_api_key_here"
$env:GRAPHRAG_API_BASE="https://your-resource-name.openai.azure.com/"
```

**Windows (Command Prompt):**
```cmd
set GRAPHRAG_API_KEY=your_api_key_here
set GRAPHRAG_API_BASE=https://your-resource-name.openai.azure.com/
```

**Linux/macOS:**
```bash
export GRAPHRAG_API_KEY="your_api_key_here"
export GRAPHRAG_API_BASE="https://your-resource-name.openai.azure.com/"
```

## Security Notes

- **Never commit API keys or sensitive information to version control**
- The `.env` file is automatically ignored by git
- Use environment variables for all sensitive configuration
- Consider using Azure Key Vault or similar services for production deployments

## Example .env File

```bash
# Copy this template and fill in your actual values
GRAPHRAG_API_KEY=sk-your-actual-api-key-here
GRAPHRAG_API_BASE=https://your-resource-name.openai.azure.com/
GRAPHRAG_API_VERSION=2024-02-15-preview
GRAPHRAG_DEPLOYMENT_NAME=gpt-4o_model
GRAPHRAG_EMBEDDING_DEPLOYMENT_NAME=text-embedding-ada-002
GRAPHRAG_OUTPUT_DIR=./output/20240721-094231/artifacts
```