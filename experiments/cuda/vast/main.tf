terraform {
  required_version = ">= 1.6, < 2.0"

  backend "local" {}

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "6.72.0"
    }
    vastai = {
      source  = "berops/vastai"
      version = "0.1.1"
    }
  }
}

provider "vastai" {
  api_url = "https://console.vast.ai"
}

resource "vastai_instance" "smoke" {
  count      = var.launch ? 1 : 0
  depends_on = [aws_s3_bucket_public_access_block.transfer]

  label          = var.run_label
  image          = var.image
  image_login    = var.image_login
  vm             = false
  runtype        = "args"
  args           = ["/opt/qwen-commit/startup.py", jsonencode(var.run_config)]
  cancel_unavail = true
  disk           = var.offer_limits.disk_gb

  lifecycle {
    precondition {
      condition     = var.run_config != null
      error_message = "Provide the container run configuration before launching."
    }
  }

  search_offer {
    type              = "ondemand"
    gpu_name          = { in = distinct([for name in var.gpu_names : trimspace(name)]) }
    num_gpus          = { eq = 1 }
    gpu_ram           = { gte = var.offer_limits.gpu_ram_mb }
    cpu_arch          = { eq = "amd64" }
    cuda_max_good     = { gte = 13.2 }
    disk_space        = { gte = var.offer_limits.disk_gb }
    allocated_storage = var.offer_limits.disk_gb
    duration          = { gte = var.rental_seconds + 300 }
    reliability       = { gte = 0.98 }
    verified          = { eq = true }
    inet_down         = { gte = 100 }
    inet_down_cost    = { lte = var.offer_limits.max_usd_per_gb }
    inet_up_cost      = { lte = var.offer_limits.max_usd_per_gb }
    dph_total         = { lte = var.max_hourly_price }
    order             = [["dph_total", "asc"]]
  }
}

output "instance" {
  value = var.launch ? {
    id           = vastai_instance.smoke[0].id
    hourly_price = vastai_instance.smoke[0].dph_total
    gpu_name     = vastai_instance.smoke[0].gpu_name
  } : null
}
