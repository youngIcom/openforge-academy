const creatorName = (import.meta.env.VITE_CREATOR_NAME as string | undefined) || 'Yesaya'
const creatorGithubUrl =
  (import.meta.env.VITE_CREATOR_GITHUB_URL as string | undefined) ||
  'https://github.com/youngIcom'
const creatorLinkedinUrl =
  (import.meta.env.VITE_CREATOR_LINKEDIN_URL as string | undefined) ||
  'https://www.linkedin.com/in/yesaya-situmorang-19654222b'

const lynkUrl =
  (import.meta.env.VITE_SUPPORT_LYNK_URL as string | undefined) ||
  'https://lynk.id/youngcuan'

export function isPlaceholderUrl(url: string): boolean {
  return url.includes('your-username') || url.includes('your-linkedin-username')
}

export const siteConfig = {
  brandName: 'OpenForge Academy',
  repoUrl: 'https://github.com/youngIcom/openforge-academy',
  creator: {
    name: creatorName,
    githubHandle: 'youngIcom',
    githubUrl: creatorGithubUrl,
    linkedinUrl: creatorLinkedinUrl,
  },
  support: {
    lynkUrl,
  },
}
