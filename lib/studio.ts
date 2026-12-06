/** Routes that live inside the sidebar app instead of the marketing site. */
export const STUDIO_PATHS = ["/dashboard", "/practice", "/questions", "/history"];

export function isStudioPath(pathname: string | null) {
  return Boolean(pathname && STUDIO_PATHS.some((p) => pathname === p || pathname.startsWith(`${p}/`)));
}
