import java.io.*;
import java.util.*;

/** Read-only output oracle. Calls unmodified author parsers and WSC methods. */
public class ResearchOutputCheck {
  public static void main(String[] args) throws Exception {
    List<String> permissions=new ArrayList<>();
    List<Double> sizes=new ArrayList<>();
    if(args[0].equals("ABAC")) {
      edu.dar.util.Parser.parseInputFile(args[1]);
      for(edu.dar.util.Rule r:edu.dar.util.Parser.config.getRuleList()) sizes.add((double)r.getSize());
      for(edu.dar.util.Triple<String,String,String> t:edu.dar.util.Parser.config.getCoveredUP())
        permissions.add(t.getFirst()+"\t"+t.getThird()+"\t"+t.getSecond());
    } else if(args[0].equals("ORAL2")) {
      learningdatagenerator.Config c=new learningdatagenerator.Config();
      learningdatagenerator.Parser.parseInputFile(args[1],c);
      for(learningdatagenerator.Rule r:c.getRuleModel()) sizes.add((double)r.getWSC());
      for(learningdatagenerator.Triple<String,String,String> t:c.getUPList())
        permissions.add(t.getFirst()+"\t"+t.getSecond()+"\t"+t.getThird());
    } else throw new IllegalArgumentException("Unsupported policy grammar");
    Collections.sort(permissions);
    try(PrintWriter out=new PrintWriter(args[2])) { for(String p:permissions)out.println(p); }
    try(PrintWriter out=new PrintWriter(args[3])) {
      out.println("{\"native_wsc\":"+sizes.stream().mapToDouble(Double::doubleValue).sum()+
                  ",\"per_rule_wsc\":"+sizes.toString()+",\"rules\":"+sizes.size()+"}");
    }
  }
}
