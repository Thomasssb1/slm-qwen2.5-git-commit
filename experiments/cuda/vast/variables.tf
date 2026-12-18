variable "aws_region" {
  type    = string
  default = "eu-west-2"
}

variable "launch" {
  description = "Create storage first; launch after the runner prepares the container run configuration."
  type        = bool
  default     = false
}

variable "image" {
  description = "Published image pinned by registry digest."
  type        = string
}

variable "image_login" {
  description = "Optional docker login arguments for a private registry."
  type        = string
  sensitive   = true
  default     = null
}

variable "run_config" {
  type = object({
    run_id        = string
    check         = optional(string, "cuda")
    sample_sha256 = optional(string)
    sample_url    = optional(string)
    result_url    = string
    refresh_url   = optional(string)
    hold_seconds  = number
  })
  sensitive = true
  default   = null

  validation {
    condition     = var.run_config == null ? true : contains(["model", "inference"], var.run_config.check) || (contains(["cuda", "validation", "judge"], var.run_config.check) && var.run_config.sample_url != null && var.run_config.sample_sha256 != null)
    error_message = "Choose cuda/validation/judge with an input URL and checksum, or model/inference without a dataset."
  }
}

variable "run_label" {
  type = string
}

variable "gpu_names" {
  description = "Allowed Vast GPU model names. Offers are ranked by price, not list order."
  type        = list(string)
  default     = ["RTX 3090", "RTX PRO 4000"]
  nullable    = false

  validation {
    condition     = length(var.gpu_names) > 0 && alltrue([for name in var.gpu_names : try(trimspace(name) != "", false)])
    error_message = "Provide at least one nonblank GPU model name."
  }
}

variable "max_hourly_price" {
  type    = number
  default = 0.50

  validation {
    condition     = var.max_hourly_price > 0 && var.max_hourly_price <= 10
    error_message = "Use a positive hourly limit no greater than $10."
  }
}

variable "rental_seconds" {
  type = number
}

variable "offer_limits" {
  description = "Minimum GPU RAM in MB, rented disk in GB and maximum transfer price per GB in each direction."
  type = object({
    gpu_ram_mb     = optional(number, 24000)
    disk_gb        = optional(number, 80)
    max_usd_per_gb = optional(number, 0.01)
  })
  default = {}

  validation {
    condition     = var.offer_limits.gpu_ram_mb >= 24000 && var.offer_limits.disk_gb >= 80 && var.offer_limits.max_usd_per_gb >= 0 && var.offer_limits.max_usd_per_gb <= 0.01
    error_message = "Offer limits may only tighten the default hardware and transfer constraints."
  }
}
